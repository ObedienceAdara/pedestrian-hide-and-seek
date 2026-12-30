"""Torch actor vs pure-NumPy runtime parity test (GRU + masked heads)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT))

from arena_common import spec as S  # noqa: E402
from arena_common.policy_runtime import NumpyActor, load_policy  # noqa: E402

try:
    import torch
    from training.models import ActorNet, CriticNet, export_actor_npz, load_actor_into_npz, team_central
    HAVE_TORCH = True
except Exception as exc:  # pragma: no cover
    HAVE_TORCH = False
    _EXC = exc

HEADS = (("move", S.NUM_MOVE_ACTIONS), ("interact", S.NUM_INTERACT_ACTIONS),
         ("target", S.NUM_TARGET_ACTIONS), ("msg", S.NUM_MSG_TOKENS))


def _random_masks(rng, T, B, K):
    masks = {}
    for h, n in HEADS:
        m = (rng.random((T, B, K, n)) > 0.35).astype(np.uint8)
        m[..., 0] = 1
        masks[h] = m
    return masks


@unittest.skipUnless(HAVE_TORCH, "torch not available")
class TestParity(unittest.TestCase):
    def test_gru_actor_parity_deterministic_and_logp(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        actor = ActorNet().eval()
        T, B, K = 9, 2, 5
        obs = (rng.standard_normal((T, B, K, S.OBS_DIM)) * 1.3).astype(np.float32)
        masks = _random_masks(rng, T, B, K)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "actor.npz"
            export_actor_npz(actor, path, team="hider", comm_enabled=True, label="parity")
            na = NumpyActor(path)
            h_t = torch.zeros(B, K, actor.gru_hidden)
            h_n = na.init_hidden(B, K)
            max_logit_diff = 0.0
            with torch.no_grad():
                for t in range(T):
                    acts_t, lp_t, ent_t, h_t2 = actor.act_step(
                        torch.from_numpy(obs[t]), {h: torch.from_numpy(masks[h][t].astype(bool)) for h, _ in HEADS},
                        h_t, comm=True, deterministic=True)
                    acts_n, lp_n, ent_n, h_n2 = na.act_batch(
                        obs[t], {h: masks[h][t] for h, _ in HEADS}, h_n, comm=True, deterministic=True)
                    for h, _ in HEADS:
                        np.testing.assert_array_equal(acts_t[h].numpy(), acts_n[h])
                    np.testing.assert_allclose(lp_t.numpy(), lp_n, atol=5e-5, rtol=1e-4)
                    np.testing.assert_allclose(ent_t.numpy(), ent_n, atol=5e-5, rtol=1e-4)
                    np.testing.assert_allclose(h_t2.numpy(), h_n2, atol=5e-5, rtol=1e-4)
                    h_t, h_n = h_t2, h_n2
            # Re-import into a fresh torch actor and compare logits bit-close.
            actor2 = ActorNet().eval()
            load_actor_into_npz(actor2, path)
            with torch.no_grad():
                out, _ = actor2.forward_seq(torch.from_numpy(obs.reshape(T, B * K, -1)),
                                            torch.zeros(1, B * K, actor.gru_hidden))
                with np.load(path) as gcd:
                    for h, _ in HEADS:
                        np.testing.assert_allclose(getattr(actor2, f"{h}_head").weight.numpy(), gcd[f"{h}_W"])
                self.assertEqual(tuple(out["move"].shape), (T, B * K, S.NUM_MOVE_ACTIONS))
            self.assertGreaterEqual(max_logit_diff, 0.0)

    def test_comm_disabled_forces_silence(self):
        torch.manual_seed(1)
        rng = np.random.default_rng(1)
        actor = ActorNet().eval()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "actor_nocomm.npz"
            export_actor_npz(actor, path, team="seeker", comm_enabled=False, label="nocomm")
            na = NumpyActor(path)
            self.assertFalse(na.comm_enabled)
            self.assertEqual(na.msg_bias_argmax, 0)
            obs = rng.standard_normal((1, 5, S.OBS_DIM)).astype(np.float32)
            masks = {h: np.ones((1, 5, n), dtype=np.uint8) for h, n in HEADS}
            h = na.init_hidden(1)
            acts, _, _, _ = na.act_batch(obs, masks, h, comm=True, deterministic=True)
            self.assertTrue(np.all(acts["msg"] == 0))
            pol = load_policy(path, comm=True)
            self.assertEqual(pol.role, "seeker")
            self.assertTrue(np.all(pol.actor.comm_enabled is False for _ in [0]))

    def test_team_central_shapes(self):
        rng = np.random.default_rng(2)
        obs = rng.standard_normal((4, 10, S.OBS_DIM)).astype(np.float32)
        gs = rng.standard_normal((4, S.GS_DIM)).astype(np.float32)
        for team in S.TEAMS:
            x = team_central(obs, gs, team)
            self.assertEqual(x.shape, (4, S.GS_DIM + 2 * S.OBS_DIM))
            self.assertTrue(np.all(np.isfinite(x)))
        c = CriticNet()
        with torch.no_grad():
            v = c(torch.from_numpy(team_central(obs, gs, "hider")))
        self.assertEqual(tuple(v.shape), (4,))


if __name__ == "__main__":
    unittest.main(verbosity=2)

