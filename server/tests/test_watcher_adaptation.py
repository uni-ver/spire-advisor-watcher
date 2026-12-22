"""Tests for Watcher modded character adaptation, EmitHiddenPowers (bit 28), and multi-vocab auto-switching."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_SERVER_DIR = _TESTS_DIR.parent
_REPO_DIR = _SERVER_DIR.parent
for _p in (_SERVER_DIR, _TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import infer as infer_mod
import spire.schema as S
from spire.vocab import Catalog, Vocab
from test_server import _pack_obs_frame, _save_synthetic_ckpt

WATCHER_VOCAB_DIR = _REPO_DIR / "vocab" / "watcher"
VANILLA_VOCAB_DIR = _REPO_DIR / "vocab"


def _resolve_optional_ckpt(env_var: str, fallback_names: tuple[str, ...]) -> Path | None:
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        p = Path(env_val)
        return p if p.is_file() else None
    models_dir = _REPO_DIR / "models"
    if models_dir.is_dir():
        for name in fallback_names:
            cand = models_dir / name
            if cand.is_file():
                return cand
    return None


REAL_WATCHER_CKPT = _resolve_optional_ckpt(
    "SPIREADVISOR_TEST_WATCHER_CKPT",
    ("watcher_u071035.pt",),
)
REAL_WATCHER_U80041_CKPT = _resolve_optional_ckpt(
    "SPIREADVISOR_TEST_WATCHER_MECH_CKPT",
    ("watcher_u086462.pt", "watcher_u080041.pt", "u080041.pt"),
)


class TestWatcherAdaptation(unittest.TestCase):
    def test_watcher_character_normalization_and_discovery(self) -> None:
        self.assertEqual(infer_mod._normalize_character_name("watcher"), "WATCHER")
        self.assertEqual(infer_mod._normalize_character_name("THE_WATCHER"), "WATCHER")
        self.assertEqual(infer_mod._infer_character_from_text("watcher_u071035"), "WATCHER")
        self.assertEqual(infer_mod._infer_character_from_text("W1-watcher-4m"), "WATCHER")
        self.assertEqual(infer_mod._infer_character_from_text("观者-u71035"), "WATCHER")
        self.assertIn("WATCHER", infer_mod._KNOWN_CHARACTERS)
        self.assertEqual(int(S.ResetFlag.EMIT_HIDDEN_POWERS), 1 << 28)

    def test_watcher_vocab_bundle_and_candidate_discovery(self) -> None:
        self.assertTrue((WATCHER_VOCAB_DIR / "vocab.json").is_file())
        self.assertTrue((WATCHER_VOCAB_DIR / "catalog.json").is_file())
        self.assertTrue((WATCHER_VOCAB_DIR / "fair-localization-eng.json").is_file())

        wv = Vocab.load(WATCHER_VOCAB_DIR / "vocab.json")
        wc = Catalog.load(WATCHER_VOCAB_DIR / "catalog.json", wv)
        self.assertEqual(wv.hash, infer_mod.VOCAB_HASH_WATCHER_V01140)
        self.assertEqual(wc.hash, infer_mod.CATALOG_HASH_WATCHER_V01140)
        self.assertIn("WATCHER", wv["character"].entries)
        self.assertIn("WRATH", wv["power"].entries)
        self.assertIn("CALM", wv["power"].entries)
        self.assertIn("DIVINITY", wv["power"].entries)

        dirs = infer_mod.candidate_vocab_dirs(
            Path("dummy/watcher_u071035.pt"),
            {"vocab": "vocab.json", "catalog": "catalog.json"},
            vocab_dir=VANILLA_VOCAB_DIR,
        )
        self.assertIn(WATCHER_VOCAB_DIR.resolve(), [d.resolve() for d in dirs])

    def test_multi_vocab_auto_switch_between_vanilla_and_watcher(self) -> None:
        vanilla_v = Vocab.load(VANILLA_VOCAB_DIR / "vocab.json")
        vanilla_c = Catalog.load(VANILLA_VOCAB_DIR / "catalog.json", vanilla_v)
        watcher_v = Vocab.load(WATCHER_VOCAB_DIR / "vocab.json")
        watcher_c = Catalog.load(WATCHER_VOCAB_DIR / "catalog.json", watcher_v)

        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            silent_ckpt = models_dir / "SILENT-test-v100-ema.pt"
            watcher_ckpt = models_dir / "WATCHER-test-v200-ema.pt"
            _save_synthetic_ckpt(
                silent_ckpt,
                vocab=vanilla_v,
                catalog=vanilla_c,
                version=100,
                character="SILENT",
            )
            watcher_rf = int(S.RESET_FLAGS_DEFAULT) | int(S.ResetFlag.EMIT_HIDDEN_POWERS)
            _save_synthetic_ckpt(
                watcher_ckpt,
                vocab=watcher_v,
                catalog=watcher_c,
                version=200,
                character="WATCHER",
                actor_reset_flags=watcher_rf,
            )

            engine = infer_mod.AdvisorEngine(
                silent_ckpt,
                device="cpu",
                vocab_dir=VANILLA_VOCAB_DIR,
                models_dir=models_dir,
                allow_auto_switch=True,
                selection_mode="auto",
            )
            self.assertEqual(engine.model.effective_character, "SILENT")
            self.assertEqual(engine.model.vocab.hash, vanilla_v.hash)

            # 1. Start Watcher run while client is still encoding under vanilla vocab (character_id=<UNK>, character hint="WATCHER")
            f_vanilla_unk = _pack_obs_frame(
                vocab_hash=vanilla_v.hash,
                catalog_hash=vanilla_c.hash,
                seats=[(0, 1, 5)],  # <UNK> in vanilla vocab
                episode_id=10,
                step_id=1,
            )
            r1 = engine.handle_request(
                {
                    "op": "infer",
                    "id": 1,
                    "game": "g-watcher",
                    "reset_flags": engine.model.reset_flags,
                    "character": "WATCHER",
                },
                f_vanilla_unk,
            )
            self.assertFalse(r1["ok"])
            self.assertEqual(r1.get("error_code"), "vocab_hash_mismatch")
            self.assertIn("VOCAB_HASH", r1["error"])
            self.assertEqual(r1["vocab_hash"], watcher_v.hash)
            self.assertEqual(r1["reset_flags"], watcher_rf)
            self.assertEqual(r1["model_character"], "WATCHER")
            self.assertEqual(engine.model.vocab.hash, watcher_v.hash)

            # 2. Client switches FrameSource to Watcher vocab & reset_flags and re-sends frame
            watcher_cid = watcher_v.id("character", "WATCHER")
            f_watcher = _pack_obs_frame(
                vocab_hash=watcher_v.hash,
                catalog_hash=watcher_c.hash,
                seats=[(0, watcher_cid, 5)],
                episode_id=10,
                step_id=1,
            )
            r2 = engine.handle_request(
                {
                    "op": "infer",
                    "id": 2,
                    "game": "g-watcher",
                    "reset_flags": r1["reset_flags"],
                    "character": "WATCHER",
                },
                f_watcher,
            )
            self.assertTrue(r2["ok"], r2)
            self.assertEqual(r2["model_character"], "WATCHER")
            self.assertEqual(r2["frame_character"], "WATCHER")
            self.assertEqual(r2["vocab_hash"], watcher_v.hash)

            # 3. Switch back to vanilla SILENT run (encoded under current Watcher vocab) -> server auto-switches back and negotiates vanilla vocab_hash
            f_silent_in_watcher_vocab = _pack_obs_frame(
                vocab_hash=watcher_v.hash,
                catalog_hash=watcher_c.hash,
                seats=[(0, watcher_v.id("character", "SILENT"), 5)],
                episode_id=11,
                step_id=1,
            )
            r3 = engine.handle_request(
                {
                    "op": "infer",
                    "id": 3,
                    "game": "g-silent",
                    "reset_flags": r1["reset_flags"],
                    "character": "SILENT",
                },
                f_silent_in_watcher_vocab,
            )
            self.assertFalse(r3["ok"])
            self.assertEqual(r3.get("error_code"), "vocab_hash_mismatch")
            self.assertEqual(r3["vocab_hash"], vanilla_v.hash)
            self.assertEqual(r3["model_character"], "SILENT")

    @unittest.skipUnless(REAL_WATCHER_CKPT is not None and REAL_WATCHER_CKPT.is_file(), "set SPIREADVISOR_TEST_WATCHER_CKPT to run real Watcher checkpoint test")
    def test_real_watcher_checkpoint_end_to_end(self) -> None:
        assert REAL_WATCHER_CKPT is not None
        engine = infer_mod.AdvisorEngine(
            REAL_WATCHER_CKPT,
            device="cpu",
            vocab_dir=VANILLA_VOCAB_DIR,
            allow_auto_switch=False,
            selection_mode="manual",
        )
        hello = engine.hello()
        self.assertTrue(hello["ok"])
        self.assertEqual(hello["model_character"], "WATCHER")
        self.assertEqual(hello["vocab_hash"], infer_mod.VOCAB_HASH_WATCHER_V01140)
        self.assertEqual(hello["catalog_hash"], infer_mod.CATALOG_HASH_WATCHER_V01140)
        self.assertEqual(hello["reset_flags"], 285211419)
        self.assertTrue(bool(hello["reset_flags"] & int(S.ResetFlag.EMIT_HIDDEN_POWERS)))

        wv = engine.model.vocab
        wc = engine.model.catalog
        assert wc is not None
        watcher_cid = wv.id("character", "WATCHER")
        wrath_pid = wv.id("power", "WRATH")
        strike_cid = wv.id("card", "WATCHER_STRIKE_P")
        vigilance_cid = wv.id("card", "WATCHER_VIGILANCE")
        self.assertGreater(watcher_cid, 1)
        self.assertGreater(wrath_pid, 1)
        self.assertGreater(strike_cid, 1)
        self.assertGreater(vigilance_cid, 1)

        f_raw = _pack_obs_frame(
            vocab_hash=wv.hash,
            catalog_hash=wc.hash,
            seats=[(0, watcher_cid, 5)],
            cards=[
                (int(S.Zone.HAND), 0, 1, strike_cid, 0),
                (int(S.Zone.HAND), 1, 1, vigilance_cid, 0),
            ],
            powers=[(0, wrath_pid, 0)],
            actions=[
                (int(S.Verb.PLAY_CARD), 0, 1),
                (int(S.Verb.PLAY_CARD), 1, -1),
                (int(S.Verb.END_TURN), -1, -1),
            ],
            episode_id=42,
            step_id=1,
            in_combat=True,
            kind=int(S.Kind.COMBAT),
            map_nodes=3,
            include_forecast=True,
            include_calc=True,
            include_struct_ref=True,
            include_public_v2=True,
        )
        resp = engine.handle_request(
            {
                "op": "infer",
                "id": 100,
                "game": "real-watcher",
                "reset_flags": 285211419,
                "character": "WATCHER",
            },
            f_raw,
        )
        self.assertTrue(resp["ok"], resp)
        self.assertEqual(resp["model_character"], "WATCHER")
        self.assertEqual(resp["frame_character"], "WATCHER")
        self.assertFalse(resp["character_mismatch"])
        self.assertTrue(0.0 <= resp["pwin"] <= 1.0)
        self.assertEqual(len(resp["actions"]), 3)

    @unittest.skipUnless(REAL_WATCHER_U80041_CKPT is not None and REAL_WATCHER_U80041_CKPT.is_file(), "set SPIREADVISOR_TEST_WATCHER_MECH_CKPT to run real watcher_mech checkpoint test")
    def test_real_watcher_u080041_watcher_mech_and_free_mode_e2e(self) -> None:
        assert REAL_WATCHER_U80041_CKPT is not None
        # Must be detected as WATCHER regardless of filename (via name or data.pkl probe)
        self.assertEqual(infer_mod.infer_character_from_ckpt_name(REAL_WATCHER_U80041_CKPT), "WATCHER")

        engine = infer_mod.AdvisorEngine(
            REAL_WATCHER_U80041_CKPT,
            device="cpu",
            vocab_dir=VANILLA_VOCAB_DIR,
            allow_auto_switch=False,
            selection_mode="manual",
        )
        hello = engine.hello()
        self.assertTrue(hello["ok"])
        self.assertEqual(hello["model_character"], "WATCHER")
        self.assertGreater(int(hello["model"]["version"]), 0)
        self.assertTrue(hello["model"]["model_config"].get("watcher_mech"))
        self.assertEqual(hello["vocab_hash"], infer_mod.VOCAB_HASH_WATCHER_V01140)
        self.assertEqual(hello["catalog_hash"], infer_mod.CATALOG_HASH_WATCHER_V01140)
        self.assertEqual(hello["reset_flags"], 285211419)

        wv = engine.model.vocab
        wc = engine.model.catalog
        assert wc is not None
        watcher_cid = wv.id("character", "WATCHER")
        wrath_pid = wv.id("power", "WRATH")
        strike_cid = wv.id("card", "WATCHER_STRIKE_P")
        vigilance_cid = wv.id("card", "WATCHER_VIGILANCE")

        f_raw = _pack_obs_frame(
            vocab_hash=wv.hash,
            catalog_hash=wc.hash,
            seats=[(0, watcher_cid, 5)],
            cards=[
                (int(S.Zone.HAND), 0, 1, strike_cid, 0),
                (int(S.Zone.HAND), 1, 1, vigilance_cid, 0),
            ],
            powers=[(0, wrath_pid, 0)],
            actions=[
                (int(S.Verb.PLAY_CARD), 0, 1),
                (int(S.Verb.PLAY_CARD), 1, -1),
                (int(S.Verb.END_TURN), -1, -1),
            ],
            episode_id=80,
            step_id=1,
            in_combat=True,
            kind=int(S.Kind.COMBAT),
            map_nodes=3,
            include_forecast=True,
            include_calc=True,
            include_struct_ref=True,
            include_public_v2=True,
        )
        resp = engine.handle_request(
            {
                "op": "infer",
                "id": 200,
                "game": "real-watcher-u80041",
                "reset_flags": 285211419,
                "character": "WATCHER",
            },
            f_raw,
        )
        self.assertTrue(resp["ok"], resp)
        self.assertEqual(resp["model_character"], "WATCHER")
        self.assertEqual(resp["frame_character"], "WATCHER")
        self.assertFalse(resp["character_mismatch"])
        self.assertTrue(0.0 <= resp["pwin"] <= 1.0)
        self.assertEqual(len(resp["actions"]), 3)

        # Verify compiled (eager backend) parity with non-compiled forward_batch_with_trunk
        from spire.proto import parse_frame
        fr = parse_frame(f_raw)
        a_e, l_e, p_e, _ = engine.model.forward_batch_with_trunk([fr], want_g=False, use_bf16=False, use_compile=False)
        a_c, l_c, p_c, _ = engine.model.forward_batch_with_trunk(
            [fr], want_g=False, use_bf16=False, use_compile=True, compile_backend="eager"
        )
        self.assertEqual(a_e, a_c)
        self.assertLess(float(abs(l_e[0] - l_c[0]).max()), 1e-5)
        self.assertLess(float(abs(p_e - p_c).max()), 1e-5)

    def test_commit_select_shop_removal_cancel_mask(self) -> None:
        from spire.cycle import CycleBan
        from spire.proto import parse_frame
        from spire.removal import load_rule
        from spire.tokenize import CYCLE_BAN_SLOTS, Tokenizer, TokenizerConfig

        wv = Vocab.load(WATCHER_VOCAB_DIR / "vocab.json")
        shop_id = wv["enum:RoomType"].index["Shop"]
        event_id = wv["enum:RoomType"].index.get("Event", 0)
        if event_id == shop_id:
            event_id = 0
        watcher_cid = wv.id("character", "WATCHER")
        strike_cid = wv.id("card", "WATCHER_STRIKE_P")
        defend_cid = wv.id("card", "WATCHER_DEFEND_P")
        tok = Tokenizer(wv, TokenizerConfig(cycle_ban=True, commit_select=True))

        def _make_removal_frame(
            *,
            step: int,
            room_type: int,
            sel_count: int,
            sel_max: int,
            actions: list[tuple[int, int, int]],
            cards: list[tuple[int, int, int, int, int]] | None = None,
        ):
            raw = _pack_obs_frame(
                vocab_hash=wv.hash,
                catalog_hash=0,
                kind=int(S.Kind.CARD_SELECT),
                kind_sub=int(S.CardSelectSub.DECK_REMOVAL),
                in_combat=False,
                room_type=room_type,
                sel_count=sel_count,
                sel_max=sel_max,
                episode_id=77,
                step_id=step,
                seats=[(0, watcher_cid, 5)],
                cards=cards if cards is not None else [
                    (int(S.Zone.CHOICE), 0, 1, strike_cid, 0),
                    (int(S.Zone.CHOICE), 1, 1, defend_cid, 0),
                ],
                actions=actions,
            )
            return parse_frame(raw)

        # 1. Ordinary / non-rule mode (removal=None, matching local Watcher free-mode deployment)
        cyc = CycleBan(wv, commit_select=True)
        cyc_fork = cyc.fork()
        self.assertEqual(cyc_fork._shop_room_id, shop_id)

        # Shop select step (SEL_COUNT=0): CANCEL must be masked
        f_shop_sel = _make_removal_frame(
            step=0,
            room_type=shop_id,
            sel_count=0,
            sel_max=1,
            actions=[
                (int(S.Verb.SELECT_CARD), 0, int(S.Table.CARDS)),
                (int(S.Verb.SELECT_CARD), 1, int(S.Table.CARDS)),
                (int(S.Verb.CANCEL), -1, -1),
            ],
        )
        s = tok.encode(f_shop_sel)
        st = cyc.observe(f_shop_sel, s)
        cancel_row = [i for i, v in enumerate(f_shop_sel.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CANCEL)][0]
        sel_row = [i for i, v in enumerate(f_shop_sel.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.SELECT_CARD)][0]
        self.assertTrue(st.banned)
        self.assertEqual(cyc.active_bans, (cancel_row,))
        cyc.record(f_shop_sel, sel_row)

        # Shop confirm step (SEL_COUNT=1): CANCEL must be masked
        f_shop_cfm = _make_removal_frame(
            step=1,
            room_type=shop_id,
            sel_count=1,
            sel_max=1,
            actions=[
                (int(S.Verb.CONFIRM_SELECTION), -1, -1),
                (int(S.Verb.CANCEL), -1, -1),
            ],
        )
        s = tok.encode(f_shop_cfm)
        st = cyc.observe(f_shop_cfm, s)
        cancel_row = [i for i, v in enumerate(f_shop_cfm.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CANCEL)][0]
        cfm_row = [i for i, v in enumerate(f_shop_cfm.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CONFIRM_SELECTION)][0]
        self.assertTrue(st.banned)
        self.assertEqual(cyc.active_bans, (cancel_row,))
        cyc.record(f_shop_cfm, cfm_row)

        # Sole CANCEL in Shop (no removable cards) is never masked
        f_shop_sole = _make_removal_frame(
            step=2,
            room_type=shop_id,
            sel_count=0,
            sel_max=1,
            cards=[],
            actions=[(int(S.Verb.CANCEL), -1, -1)],
        )
        s = tok.encode(f_shop_sole)
        st = cyc.observe(f_shop_sole, s)
        self.assertFalse(st.banned)
        self.assertEqual(cyc.active_bans, ())
        cyc.record(f_shop_sole, 0)

        # Pael's Tooth (SEL_MAX >= 5) is excluded even in Shop
        f_paels = _make_removal_frame(
            step=3,
            room_type=shop_id,
            sel_count=0,
            sel_max=5,
            actions=[
                (int(S.Verb.SELECT_CARD), 0, int(S.Table.CARDS)),
                (int(S.Verb.CANCEL), -1, -1),
            ],
        )
        s = tok.encode(f_paels)
        st = cyc.observe(f_paels, s)
        self.assertFalse(st.banned)
        self.assertEqual(cyc.active_bans, ())
        cyc.record(f_paels, 0)

        # Non-shop (Event) select step (SEL_COUNT=0): CANCEL stays legal
        cyc_evt = CycleBan(wv, commit_select=True)
        f_evt_sel = _make_removal_frame(
            step=4,
            room_type=event_id,
            sel_count=0,
            sel_max=1,
            actions=[
                (int(S.Verb.SELECT_CARD), 0, int(S.Table.CARDS)),
                (int(S.Verb.CANCEL), -1, -1),
            ],
        )
        s = tok.encode(f_evt_sel)
        st = cyc_evt.observe(f_evt_sel, s)
        self.assertFalse(st.banned)
        self.assertEqual(cyc_evt.active_bans, ())
        cyc_evt.record(f_evt_sel, 0)

        # Non-shop (Event) confirm step (SEL_COUNT=1): CANCEL is masked
        f_evt_cfm = _make_removal_frame(
            step=5,
            room_type=event_id,
            sel_count=1,
            sel_max=1,
            actions=[
                (int(S.Verb.CONFIRM_SELECTION), -1, -1),
                (int(S.Verb.CANCEL), -1, -1),
            ],
        )
        s = tok.encode(f_evt_cfm)
        st = cyc_evt.observe(f_evt_cfm, s)
        cancel_row = [i for i, v in enumerate(f_evt_cfm.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CANCEL)][0]
        cfm_row = [i for i, v in enumerate(f_evt_cfm.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CONFIRM_SELECTION)][0]
        self.assertTrue(st.banned)
        self.assertEqual(cyc_evt.active_bans, (cancel_row,))
        cyc_evt.record(f_evt_cfm, cfm_row)

        # 2. rules_mode == "free" with RemovalRule attached (vanilla vocab + ratings)
        vv = Vocab.load(VANILLA_VOCAB_DIR / "vocab.json")
        v_rule = load_rule(vv, VANILLA_VOCAB_DIR / "removal-ratings.json")
        v_shop_id = vv["enum:RoomType"].index["Shop"]
        v_tok = Tokenizer(
            vv,
            TokenizerConfig(
                cycle_ban=True,
                commit_select=True,
                removal_rule=True,
                removal_ratings=str(VANILLA_VOCAB_DIR / "removal-ratings.json"),
                rules_mode="free",
            ),
        )
        cyc_free = CycleBan(vv, commit_select=True, removal=v_rule, mode="free")
        f_v_shop = parse_frame(_pack_obs_frame(
            vocab_hash=vv.hash,
            catalog_hash=0,
            kind=int(S.Kind.CARD_SELECT),
            kind_sub=int(S.CardSelectSub.DECK_REMOVAL),
            in_combat=False,
            room_type=v_shop_id,
            sel_count=0,
            sel_max=1,
            episode_id=88,
            step_id=0,
            seats=[(0, vv.id("character", "IRONCLAD"), 5)],
            cards=[
                (int(S.Zone.CHOICE), 0, 1, vv.id("card", "STRIKE_IRONCLAD"), 0),
                (int(S.Zone.CHOICE), 1, 1, vv.id("card", "BASH"), 0),
            ],
            actions=[
                (int(S.Verb.SELECT_CARD), 0, int(S.Table.CARDS)),
                (int(S.Verb.SELECT_CARD), 1, int(S.Table.CARDS)),
                (int(S.Verb.CANCEL), -1, -1),
            ],
        ))
        rule_row, _ = v_rule.choose(f_v_shop)
        cancel_row = [i for i, v in enumerate(f_v_shop.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CANCEL)][0]
        s_free = v_tok.encode(f_v_shop)
        st_free = cyc_free.observe(f_v_shop, s_free)
        self.assertTrue(st_free.removal_rule)
        self.assertTrue(st_free.banned)
        self.assertIn(cancel_row, cyc_free.active_bans)
        self.assertEqual(int(s_free.history[-CYCLE_BAN_SLOTS]), -(rule_row + 1))
        self.assertIn(cancel_row + 1, [int(x) for x in s_free.history[-CYCLE_BAN_SLOTS + 1:]])
        cyc_free.record(f_v_shop, rule_row)

    @unittest.skipUnless(REAL_WATCHER_U80041_CKPT is not None and REAL_WATCHER_U80041_CKPT.is_file(), "set SPIREADVISOR_TEST_WATCHER_MECH_CKPT to run real watcher_mech shop removal test")
    def test_real_watcher_u080041_shop_removal_masks_cancel(self) -> None:
        assert REAL_WATCHER_U80041_CKPT is not None
        engine = infer_mod.AdvisorEngine(
            REAL_WATCHER_U80041_CKPT,
            device="cpu",
            vocab_dir=VANILLA_VOCAB_DIR,
            allow_auto_switch=False,
            selection_mode="manual",
        )
        wv = engine.model.vocab
        wc = engine.model.catalog
        assert wc is not None
        shop_id = wv["enum:RoomType"].index["Shop"]
        watcher_cid = wv.id("character", "WATCHER")
        strike_cid = wv.id("card", "WATCHER_STRIKE_P")
        defend_cid = wv.id("card", "WATCHER_DEFEND_P")

        f_sel = _pack_obs_frame(
            vocab_hash=wv.hash,
            catalog_hash=wc.hash,
            kind=int(S.Kind.CARD_SELECT),
            kind_sub=int(S.CardSelectSub.DECK_REMOVAL),
            in_combat=False,
            room_type=shop_id,
            sel_count=0,
            sel_max=1,
            episode_id=91,
            step_id=1,
            seats=[(0, watcher_cid, 5)],
            cards=[
                (int(S.Zone.CHOICE), 0, 1, strike_cid, 0),
                (int(S.Zone.CHOICE), 1, 1, defend_cid, 0),
            ],
            actions=[
                (int(S.Verb.SELECT_CARD), 0, int(S.Table.CARDS)),
                (int(S.Verb.SELECT_CARD), 1, int(S.Table.CARDS)),
                (int(S.Verb.CANCEL), -1, -1),
            ],
            map_nodes=3,
            include_forecast=True,
            include_calc=True,
            include_struct_ref=True,
            include_public_v2=True,
        )
        from spire.proto import parse_frame

        fr_sel = parse_frame(f_sel)
        sel_cancel_row = [
            i for i, v in enumerate(fr_sel.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CANCEL)
        ][0]
        r_sel = engine.handle_request(
            {"op": "infer", "id": 301, "game": "shop-rem-test", "reset_flags": 285211419, "character": "WATCHER"},
            f_sel,
        )
        self.assertTrue(r_sel["ok"], r_sel)
        self.assertIn(sel_cancel_row, r_sel["status"]["banned_rows"])
        sel_by_row = {a["row"]: a for a in r_sel["actions"]}
        self.assertTrue(sel_by_row[sel_cancel_row]["banned"])
        self.assertNotEqual(r_sel["actions"][0]["row"], sel_cancel_row)

        f_cfm = _pack_obs_frame(
            vocab_hash=wv.hash,
            catalog_hash=wc.hash,
            kind=int(S.Kind.CARD_SELECT),
            kind_sub=int(S.CardSelectSub.DECK_REMOVAL),
            in_combat=False,
            room_type=shop_id,
            sel_count=1,
            sel_max=1,
            episode_id=91,
            step_id=2,
            seats=[(0, watcher_cid, 5)],
            cards=[
                (int(S.Zone.CHOICE), 0, 1, strike_cid, 0),
                (int(S.Zone.CHOICE), 1, 1, defend_cid, 0),
            ],
            actions=[
                (int(S.Verb.CONFIRM_SELECTION), -1, -1),
                (int(S.Verb.CANCEL), -1, -1),
            ],
            map_nodes=3,
            include_forecast=True,
            include_calc=True,
            include_struct_ref=True,
            include_public_v2=True,
        )
        fr_cfm = parse_frame(f_cfm)
        cfm_cancel_row = [
            i for i, v in enumerate(fr_cfm.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CANCEL)
        ][0]
        cfm_ok_row = [
            i for i, v in enumerate(fr_cfm.actions[:, S.ActionCol.VERB]) if int(v) == int(S.Verb.CONFIRM_SELECTION)
        ][0]
        r_cfm = engine.handle_request(
            {"op": "infer", "id": 302, "game": "shop-rem-test", "reset_flags": 285211419, "character": "WATCHER"},
            f_cfm,
        )
        self.assertTrue(r_cfm["ok"], r_cfm)
        self.assertIn(cfm_cancel_row, r_cfm["status"]["banned_rows"])
        cfm_by_row = {a["row"]: a for a in r_cfm["actions"]}
        self.assertTrue(cfm_by_row[cfm_cancel_row]["banned"])
        self.assertEqual(r_cfm["actions"][0]["row"], cfm_ok_row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
