"""Zero-initialized pure-Python Watcher Mechanism Completion Module (``model.watcher_mech = True``).

Addresses the empirical representation gap on the Watcher mod character where:
  - 93/102 (91.2%) ``WATCHER_*`` cards carry all-zero mechanism features in legacy ``ClassMech``,
  - Watcher stances & powers (``WRATH``, ``CALM``, ``DIVINITY``, ``FORESEEN``, ``MANTRA``,
    ``MARK_POWER``, ``END_TURN_DEATH_POWER``, ``OMEGA_POWER``, ``RUSHDOWN_POWER``, ``LIKE_WATER_POWER``,
    ``NIRVANA_POWER``, ``ESTABLISHMENT_POWER``, ``SIMMERING_FURY_POWER``) receive zero semantic tags in
    ``TacticalMech`` (since base localization files do not contain mod text) and ``MENTAL_FORTRESS_POWER``
    is falsely tagged ``PW_COUNTDOWN``,
  - ``Ent.GLOBAL`` 52-dim zero-hop combat state in ``ClassMech`` has zero Watcher coverage (missing exact
    stance one-hot, Calm exit energy refund + Violet Lotus, Wrath 2x lethal & safe-exit checks, Mantra
    distance-to-10 Divinity arithmetic, Blasphemy ``END_TURN_DEATH_POWER`` alert, Mark/Judgment/Lesson
    Learned kill windows, and end-turn card awareness).

Design guarantees (100% pure Python — zero C#/Host/Protocol/Tokenizer changes; legacy modules untouched):
  1. **Exact ``0.0`` Step-0 forward parity** (fp32 and bf16): all 5 bias-free linear output projections
     (``card_in(32->d)``, ``creature_in(8->d)``, ``power_in(16->d)``, ``global_in(44->d)``,
     ``global_post(44->d)``) are zero-initialized and added via independent residual additions without
     widening any legacy GEMM reduction dimension.
  2. **Zero non-Watcher leakage**: static 24-dim card table is non-zero ONLY for ``WATCHER_*`` cards
     (with basic ``WATCHER_STRIKE_P`` / ``WATCHER_DEFEND_P`` remaining pure starter), static 14-dim power
     table is non-zero ONLY for Watcher powers, and live combat features are gated on Watcher presence.
  3. **Exact linear cancellation of ``MENTAL_FORTRESS_POWER`` false ``PW_COUNTDOWN``**: dedicated channel
     ``WP_FIX_FALSE_COUNTDOWN`` on ``Ent.POWER``.
  4. **Zero-hop Deck Set-Density across all screens**: 12-dim ``symlog`` deck archetype counts weighted by
     ``CardCol.COUNT`` (``Zone.DECK`` out of combat; ``Zone.HAND..Zone.PLAY`` in combat).
  5. **Static shapes, zero ``.item()``, zero dynamic branches**: ``torch.compile(fullgraph=True)`` and CUDA
     Graph safe; ``144 * d_model`` total parameters (``32,256`` on 4M ``d_model=224``, ``0.65%``;
     ``55,296`` on 19M ``d_model=384``, ``0.29%``).
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .relic_mech import (
    S_BLOCK,
    S_ENERGY,
    S_HP,
    MechShared,
    MechSlots,
    build_mech_shared,
)
from .schema import (
    CardCol,
    G,
    HandFlag,
    PotionCol,
    PowerCol,
    RelicCol,
    SeatCol,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

# --------------------------------------------------------------------------- dimensions & channel indices

N_WATCHER_CARD_STATIC = 24
N_WATCHER_CARD_LIVE = 8
WATCHER_CARD_IN_DIM = N_WATCHER_CARD_STATIC + N_WATCHER_CARD_LIVE  # 32

N_WATCHER_POWER_STATIC = 14
N_WATCHER_POWER_LIVE = 2
WATCHER_POWER_IN_DIM = N_WATCHER_POWER_STATIC + N_WATCHER_POWER_LIVE  # 16

WATCHER_CREATURE_IN_DIM = 8

WATCHER_GLOBAL_DECK_DIM = 12
WATCHER_GLOBAL_COMBAT_DIM = 32
WATCHER_GLOBAL_IN_DIM = WATCHER_GLOBAL_DECK_DIM + WATCHER_GLOBAL_COMBAT_DIM  # 44

# 24 static Watcher card mechanism column indices
W_ENTER_WRATH = 0
W_ENTER_CALM = 1
W_EXIT_STANCE = 2
W_ENTER_DIVINITY = 3
W_MANTRA_GEN = 4
W_MANTRA_PAYOFF = 5
W_STANCE_PAYOFF = 6
W_SCRY = 7
W_SCRY_PAYOFF = 8
W_RETAIN_CARD = 9
W_RETAIN_PAYOFF = 10
W_LAST_CARD_COND = 11
W_END_TURN_CARD = 12
W_EXTRA_TURN_OR_DIE = 13
W_MIRACLE_ENERGY = 14
W_CARD_CREATE = 15
W_CREATED_TOKEN = 16
W_MARK_CARD = 17
W_MULTI_HIT_OR_AOE = 18
W_BLOCK_ENGINE = 19
W_DRAW_ENGINE = 20
W_NEXT_ATK_BUFF = 21
W_MULTIPLAYER_ONLY = 22
W_STANCE_CHANGER_ANY = 23

WATCHER_CARD_STATIC_NAMES: tuple[str, ...] = (
    "W_ENTER_WRATH",
    "W_ENTER_CALM",
    "W_EXIT_STANCE",
    "W_ENTER_DIVINITY",
    "W_MANTRA_GEN",
    "W_MANTRA_PAYOFF",
    "W_STANCE_PAYOFF",
    "W_SCRY",
    "W_SCRY_PAYOFF",
    "W_RETAIN_CARD",
    "W_RETAIN_PAYOFF",
    "W_LAST_CARD_COND",
    "W_END_TURN_CARD",
    "W_EXTRA_TURN_OR_DIE",
    "W_MIRACLE_ENERGY",
    "W_CARD_CREATE",
    "W_CREATED_TOKEN",
    "W_MARK_CARD",
    "W_MULTI_HIT_OR_AOE",
    "W_BLOCK_ENGINE",
    "W_DRAW_ENGINE",
    "W_NEXT_ATK_BUFF",
    "W_MULTIPLAYER_ONLY",
    "W_STANCE_CHANGER_ANY",
)

# 12 static card columns aggregated into Ent.GLOBAL[0..11] deck set-density
WATCHER_DECK_DENSITY_COLS: tuple[int, ...] = (
    W_ENTER_WRATH,    # 0
    W_ENTER_CALM,     # 1
    W_EXIT_STANCE,    # 2
    W_MANTRA_GEN,     # 3
    W_STANCE_PAYOFF,  # 4
    W_SCRY,           # 5
    W_SCRY_PAYOFF,    # 6
    W_RETAIN_CARD,    # 7
    W_RETAIN_PAYOFF,  # 8
    W_CARD_CREATE,    # 9
    W_MARK_CARD,      # 10
    W_DRAW_ENGINE,    # 11
)

# 14 static Watcher power mechanism column indices
WP_STANCE_WRATH = 0
WP_STANCE_CALM = 1
WP_STANCE_DIVINITY = 2
WP_STANCE_FORESEEN = 3
WP_MANTRA = 4
WP_DIE_NEXT_TURN = 5
WP_STANCE_BLOCK_OR_DRAW = 6
WP_STANCE_LOCK_OR_NEXT = 7
WP_SCRY_ENGINE = 8
WP_RETAIN_OR_CREATE = 9
WP_PASSIVE_SCALING = 10
WP_ENEMY_COMBAT_MARK = 11
WP_TURN_COMBO_BUFF = 12
WP_FIX_FALSE_COUNTDOWN = 13

WATCHER_POWER_STATIC_NAMES: tuple[str, ...] = (
    "WP_STANCE_WRATH",
    "WP_STANCE_CALM",
    "WP_STANCE_DIVINITY",
    "WP_STANCE_FORESEEN",
    "WP_MANTRA",
    "WP_DIE_NEXT_TURN",
    "WP_STANCE_BLOCK_OR_DRAW",
    "WP_STANCE_LOCK_OR_NEXT",
    "WP_SCRY_ENGINE",
    "WP_RETAIN_OR_CREATE",
    "WP_PASSIVE_SCALING",
    "WP_ENEMY_COMBAT_MARK",
    "WP_TURN_COMBO_BUFF",
    "WP_FIX_FALSE_COUNTDOWN",
)

_WATCHER_POWER_TAGS: dict[str, tuple[int, ...]] = {
    "WRATH": (WP_STANCE_WRATH,),
    "CALM": (WP_STANCE_CALM,),
    "DIVINITY": (WP_STANCE_DIVINITY,),
    "FORESEEN": (WP_STANCE_FORESEEN, WP_SCRY_ENGINE),
    "MANTRA": (WP_MANTRA,),
    "END_TURN_DEATH_POWER": (WP_DIE_NEXT_TURN,),
    "MENTAL_FORTRESS_POWER": (WP_STANCE_BLOCK_OR_DRAW, WP_FIX_FALSE_COUNTDOWN),
    "RUSHDOWN_POWER": (WP_STANCE_BLOCK_OR_DRAW,),
    "LIKE_WATER_POWER": (WP_STANCE_BLOCK_OR_DRAW,),
    "RESTFUL_POWER": (WP_STANCE_BLOCK_OR_DRAW,),
    "CANNOT_CHANGE_STANCE_POWER": (WP_STANCE_LOCK_OR_NEXT,),
    "SIMMERING_FURY_POWER": (WP_STANCE_LOCK_OR_NEXT,),
    "DEEP_THOUGHT_SLEEP_POWER": (WP_STANCE_LOCK_OR_NEXT,),
    "FORESIGHT_POWER": (WP_SCRY_ENGINE,),
    "NIRVANA_POWER": (WP_SCRY_ENGINE,),
    "KNOW_FATE_POWER": (WP_SCRY_ENGINE,),
    "GUARD_NEXT_SCRY_POWER": (WP_SCRY_ENGINE,),
    "ENLIGHTEN_FATE_POWER": (WP_SCRY_ENGINE, WP_MANTRA),
    "ESTABLISHMENT_POWER": (WP_RETAIN_OR_CREATE,),
    "MASTER_REALITY_POWER": (WP_RETAIN_OR_CREATE,),
    "BATTLE_HYMN_POWER": (WP_RETAIN_OR_CREATE,),
    "STUDY_POWER": (WP_RETAIN_OR_CREATE,),
    "COLLECT_POWER": (WP_RETAIN_OR_CREATE,),
    "DEVA_POWER": (WP_PASSIVE_SCALING,),
    "DEVOTION_POWER": (WP_PASSIVE_SCALING, WP_MANTRA),
    "OMEGA_POWER": (WP_PASSIVE_SCALING,),
    "WISH_PLATED_ARMOR_POWER": (WP_PASSIVE_SCALING,),
    "ENERGY_DOWN_POWER": (WP_PASSIVE_SCALING,),
    "GOSPEL_POWER": (WP_PASSIVE_SCALING, WP_MANTRA),
    "DIVINE_DOOM_POWER": (WP_PASSIVE_SCALING,),
    "MARK_POWER": (WP_ENEMY_COMBAT_MARK,),
    "BLOCK_RETURN_POWER": (WP_ENEMY_COMBAT_MARK,),
    "CONFUSION_POWER": (WP_ENEMY_COMBAT_MARK,),
    "WAVE_OF_THE_HAND_POWER": (WP_TURN_COMBO_BUFF,),
    "COLD_OBSERVATION_POWER": (WP_TURN_COMBO_BUFF,),
    "WATCHER_EXTRA_TURN_POWER": (WP_TURN_COMBO_BUFF,),
    "BLESS_PROPHECY_DAMAGE_POWER": (WP_TURN_COMBO_BUFF,),
    "OMNISCIENCE_DOUBLE_POWER": (WP_TURN_COMBO_BUFF,),
    "YANG_DEXTERITY_POWER": (WP_TURN_COMBO_BUFF,),
}


def _opt_id(vocab: Vocab | None, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


# --------------------------------------------------------------------------- deterministic static tables


def parse_watcher_card_mech(name: str, rec: Mapping[str, Any]) -> np.ndarray:
    """Deterministically parse one ``catalog.json`` card record (level 0) into 24 Watcher mechanism channels.

    Returns an all-zero vector for every non-Watcher card as well as basic ``WATCHER_STRIKE_P`` and
    ``WATCHER_DEFEND_P``.
    """
    vec = np.zeros(N_WATCHER_CARD_STATIC, dtype=np.float32)
    nm = name.upper()
    pool = str(rec.get("pool") or "")
    ch = str(rec.get("character") or "").upper()
    if not (nm.startswith("WATCHER_") or ch == "WATCHER" or pool == "WATCHER_CARD_POOL"):
        return vec
    if nm in ("WATCHER_STRIKE_P", "WATCHER_DEFEND_P"):
        return vec

    txt = str(rec.get("text") or "")
    tl = txt.lower()
    kws = {str(k) for k in (rec.get("keywords") or ())}

    # [0]: Enter Wrath (excludes multiplayer-only Mockery which gives Wrath to other players)
    if nm in (
        "WATCHER_ERUPTION_P",
        "WATCHER_TANTRUM",
        "WATCHER_CRESCENDO",
        "WATCHER_INDIGNATION",
        "WATCHER_CATACLYSM",
        "WATCHER_SIMMERING_FURY",
        "WATCHER_STANCE_POTION_WRATH_CHOICE",
    ) or ("enter [gold]wrath[/gold]" in tl and "all other players" not in tl):
        vec[W_ENTER_WRATH] = 1.0

    # [1]: Enter Calm (excludes multiplayer-only Persuasion)
    if nm in (
        "WATCHER_VIGILANCE",
        "WATCHER_FEAR_NO_EVIL",
        "WATCHER_INNER_PEACE",
        "WATCHER_MEDITATE",
        "WATCHER_TRANQUILITY",
        "WATCHER_SERENITY",
        "WATCHER_STANCE_POTION_CALM_CHOICE",
    ) or ("enter [gold]calm[/gold]" in tl and "all other players" not in tl):
        vec[W_ENTER_CALM] = 1.0

    # [2]: Exit Stance
    if nm in ("WATCHER_EMPTY_BODY", "WATCHER_EMPTY_FIST", "WATCHER_EMPTY_MIND") or "exit your [gold]stance[/gold]" in tl:
        vec[W_EXIT_STANCE] = 1.0

    # [3]: Direct Enter Divinity (excludes multiplayer-only Sanctification)
    if nm == "WATCHER_BLASPHEMY" or ("enter [gold]divinity[/gold]" in tl and "all other players" not in tl):
        vec[W_ENTER_DIVINITY] = 1.0

    # [4]: Mantra generators
    if nm in ("WATCHER_PROSTRATE", "WATCHER_PRAY", "WATCHER_WORSHIP", "WATCHER_DEVOTION", "WATCHER_PREACH") or (
        "gain" in tl and "[gold]mantra[/gold]" in tl
    ):
        vec[W_MANTRA_GEN] = 1.0

    # [5]: Mantra / Divinity payoffs
    if nm in ("WATCHER_BRILLIANCE", "WATCHER_PREACH") or "equal to [gold]mantra[/gold]" in tl:
        vec[W_MANTRA_PAYOFF] = 1.0

    # [6]: Stance-change or stance-conditional payoffs
    if nm in (
        "WATCHER_FLURRY_OF_BLOWS",
        "WATCHER_HALT",
        "WATCHER_MENTAL_FORTRESS",
        "WATCHER_RUSHDOWN",
        "WATCHER_LIKE_WATER",
        "WATCHER_INDIGNATION",
        "WATCHER_INNER_PEACE",
        "WATCHER_SERENITY",
    ) or "whenever you change [gold]stances[/gold]" in tl or "if you are in [gold]" in tl:
        vec[W_STANCE_PAYOFF] = 1.0

    # [7]: Scry cards & Scry engine
    if nm in ("WATCHER_CUT_THROUGH_FATE", "WATCHER_JUST_LUCKY", "WATCHER_THIRD_EYE", "WATCHER_FORESIGHT") or (
        "[gold]scry[/gold]" in tl and "when discarded via" not in tl and "whenever you [gold]scry[/gold]" not in tl
    ):
        vec[W_SCRY] = 1.0

    # [8]: Scry payoffs / discarded-via-Scry triggers
    if nm in ("WATCHER_WEAVE", "WATCHER_NIRVANA", "WATCHER_REVELATION_P", "WATCHER_HYMN_V2") or (
        "whenever you [gold]scry[/gold]" in tl or "when discarded via [gold]scry[/gold]" in tl
    ):
        vec[W_SCRY_PAYOFF] = 1.0

    # [9]: Retain cards
    if "Retain" in kws:
        vec[W_RETAIN_CARD] = 1.0

    # [10]: Retain scaling / Retain engine
    if nm in (
        "WATCHER_ESTABLISHMENT",
        "WATCHER_MEDITATE",
        "WATCHER_PERSEVERANCE",
        "WATCHER_SANDS_OF_TIME",
        "WATCHER_WINDMILL_STRIKE",
    ) or "when retained" in tl or "whenever a card is retained" in tl:
        vec[W_RETAIN_PAYOFF] = 1.0

    # [11]: Last-card-played-type conditionals
    if nm in ("WATCHER_CRUSH_JOINTS", "WATCHER_FOLLOW_UP", "WATCHER_SANCTITY", "WATCHER_SASH_WHIP") or (
        "if the last card played" in tl
    ):
        vec[W_LAST_CARD_COND] = 1.0

    # [12]: Ends your turn immediately
    if nm in ("WATCHER_CONCLUDE", "WATCHER_MEDITATE", "WATCHER_VAULT", "WATCHER_RELINQUISH") or "end your turn" in tl:
        vec[W_END_TURN_CARD] = 1.0

    # [13]: Extra turn / die next turn commitment
    if nm in ("WATCHER_BLASPHEMY", "WATCHER_VAULT", "WATCHER_SANCTIFICATION") or "die next turn" in tl or "extra turn" in tl:
        vec[W_EXTRA_TURN_OR_DIE] = 1.0

    # [14]: Energy / Miracle generators & free attack
    if nm in (
        "WATCHER_MIRACLE",
        "WATCHER_DEUS_EX_MACHINA",
        "WATCHER_COLLECT",
        "WATCHER_DEVA_FORM",
        "WATCHER_SWIVEL",
        "WATCHER_FOLLOW_UP",
        "WATCHER_REVELATION_P",
    ):
        vec[W_MIRACLE_ENERGY] = 1.0

    # [15]: Creates cards in combat (synergizes with Master Reality / Establishment)
    if nm in (
        "WATCHER_CARVE_REALITY",
        "WATCHER_DECEIVE_REALITY",
        "WATCHER_BATTLE_HYMN",
        "WATCHER_EVALUATE",
        "WATCHER_PRAY",
        "WATCHER_STUDY",
        "WATCHER_REACH_HEAVEN",
        "WATCHER_ALPHA",
        "WATCHER_BETA",
        "WATCHER_CONJURE_BLADE",
        "WATCHER_FOREIGN_INFLUENCE",
        "WATCHER_COLLECT",
        "WATCHER_DEUS_EX_MACHINA",
        "WATCHER_MASTER_REALITY",
    ):
        vec[W_CARD_CREATE] = 1.0

    # [16]: Created token cards
    if nm in (
        "WATCHER_SMITE",
        "WATCHER_SAFETY",
        "WATCHER_INSIGHT",
        "WATCHER_MIRACLE",
        "WATCHER_THROUGH_VIOLENCE",
        "WATCHER_EXPUNGER",
        "WATCHER_BETA",
        "WATCHER_OMEGA",
    ) or pool == "TOKEN_CARD_POOL":
        vec[W_CREATED_TOKEN] = 1.0

    # [17]: Mark / Pressure Points
    if nm == "WATCHER_PRESSURE_POINTS" or "[gold]mark[/gold]" in tl:
        vec[W_MARK_CARD] = 1.0

    # [18]: Multi-hit / AoE attacks (high synergy with Wrath / Divinity / Vigor / Talk to the Hand)
    if nm in (
        "WATCHER_TANTRUM",
        "WATCHER_FLYING_SLEEVES",
        "WATCHER_RAGNAROK",
        "WATCHER_BOWLING_BASH",
        "WATCHER_EXPUNGER",
        "WATCHER_CATACLYSM",
        "WATCHER_CONCLUDE",
        "WATCHER_CONSECRATE",
    ):
        vec[W_MULTI_HIT_OR_AOE] = 1.0

    # [19]: Block engine & defensive payoffs
    if nm in (
        "WATCHER_TALK_TO_THE_HAND",
        "WATCHER_WALLOP",
        "WATCHER_COLD_OBSERVATION",
        "WATCHER_SPIRIT_SHIELD",
        "WATCHER_WAVE_OF_THE_HAND",
        "WATCHER_MENTAL_FORTRESS",
        "WATCHER_HALT",
        "WATCHER_LIKE_WATER",
        "WATCHER_NIRVANA",
        "WATCHER_SERENITY",
        "WATCHER_WISH_LIVE_FOREVER",
    ):
        vec[W_BLOCK_ENGINE] = 1.0

    # [20]: Draw / tutor / replay engine
    if nm in (
        "WATCHER_SCRAWL_P",
        "WATCHER_WHEEL_KICK",
        "WATCHER_EMPTY_MIND",
        "WATCHER_INNER_PEACE",
        "WATCHER_CUT_THROUGH_FATE",
        "WATCHER_INSIGHT",
        "WATCHER_OMNISCIENCE",
        "WATCHER_RUSHDOWN",
        "WATCHER_SANCTITY",
        "WATCHER_SIMMERING_FURY",
        "WATCHER_STUDY",
    ):
        vec[W_DRAW_ENGINE] = 1.0

    # [21]: Next-attack buffs, scaling powers & special finishers/utilities
    if nm in (
        "WATCHER_WREATH_OF_FLAME",
        "WATCHER_SWIVEL",
        "WATCHER_SIGNATURE_MOVE",
        "WATCHER_JUDGMENT",
        "WATCHER_LESSON_LEARNED",
        "WATCHER_FASTING2",
        "WATCHER_WISH_P",
        "WATCHER_WISH_ALMIGHTY",
        "WATCHER_WISH_FAME_AND_FORTUNE",
        "WATCHER_DRAW_TALISMAN",
        "WATCHER_DRAW_TALISMAN_DIRECTED_HAND",
        "WATCHER_DRAW_TALISMAN_RANDOM_DECK",
        "WATCHER_OMEGA",
    ):
        vec[W_NEXT_ATK_BUFF] = 1.0

    # [22]: Multiplayer-only / co-op cards (dead or suicidal in solo play)
    if nm in ("WATCHER_MOCKERY", "WATCHER_PERSUASION", "WATCHER_SANCTIFICATION", "WATCHER_RELINQUISH") or (
        "all other players" in tl
    ):
        vec[W_MULTIPLAYER_ONLY] = 1.0

    # [23]: Any immediate stance changer (triggers Mental Fortress / Flurry of Blows)
    if (
        vec[W_ENTER_WRATH] > 0.5
        or vec[W_ENTER_CALM] > 0.5
        or vec[W_EXIT_STANCE] > 0.5
        or vec[W_ENTER_DIVINITY] > 0.5
    ) and nm != "WATCHER_SIMMERING_FURY":
        vec[W_STANCE_CHANGER_ANY] = 1.0

    return vec


def build_watcher_card_table(catalog: Catalog | None, n_cards: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic ``((n_cards, 24) float32 card mech table, (n_cards,) bool is_attack)``."""
    if catalog is None:
        rows = 0 if n_cards is None else int(n_cards)
        return (
            np.zeros((rows, N_WATCHER_CARD_STATIC), dtype=np.float32),
            np.zeros((rows,), dtype=np.bool_),
        )
    vocab = catalog.vocab
    c_entries = vocab["card"].entries if "card" in vocab.categories else ()
    rows = len(c_entries) if n_cards is None else int(n_cards)
    tbl = np.zeros((rows, N_WATCHER_CARD_STATIC), dtype=np.float32)
    is_atk = np.zeros((rows,), dtype=np.bool_)
    for idx, levels in catalog.entries.get("card", {}).items():
        if 0 <= idx < rows and isinstance(levels, list) and levels and isinstance(levels[0], Mapping):
            nm = c_entries[idx] if idx < len(c_entries) else ""
            rec = levels[0]
            tbl[idx] = parse_watcher_card_mech(nm, rec)
            if str(rec.get("type") or "") == "Attack":
                is_atk[idx] = True
    return tbl, is_atk


def build_watcher_power_table(vocab: Vocab | None, n_powers: int | None = None) -> np.ndarray:
    """Build deterministic ``(n_powers, 14)`` float32 Watcher power mechanism table."""
    if vocab is None or "power" not in vocab.categories:
        rows = 0 if n_powers is None else int(n_powers)
        return np.zeros((rows, N_WATCHER_POWER_STATIC), dtype=np.float32)
    p_entries = vocab["power"].entries
    rows = len(p_entries) if n_powers is None else int(n_powers)
    tbl = np.zeros((rows, N_WATCHER_POWER_STATIC), dtype=np.float32)
    for idx, nm in enumerate(p_entries):
        if idx >= rows:
            break
        cols = _WATCHER_POWER_TAGS.get(nm.upper())
        if cols is not None:
            for c in cols:
                tbl[idx, c] = 1.0
    return tbl


def watcher_mech_init(d_model: int, init_std: float = 0.02) -> dict[str, Tensor]:
    """Deterministic zero-initialized parameter tensors for :class:`WatcherMechModule`."""
    del init_std
    return {
        "card_in.weight": torch.zeros(d_model, WATCHER_CARD_IN_DIM),
        "creature_in.weight": torch.zeros(d_model, WATCHER_CREATURE_IN_DIM),
        "power_in.weight": torch.zeros(d_model, WATCHER_POWER_IN_DIM),
        "global_in.weight": torch.zeros(d_model, WATCHER_GLOBAL_IN_DIM),
        "global_post.weight": torch.zeros(d_model, WATCHER_GLOBAL_IN_DIM),
    }


# --------------------------------------------------------------------------- module


class WatcherMechModule(nn.Module):
    """Zero-initialized pure-Python Watcher mechanism completion module attached to :class:`~spire.model.SpireNet`.

    Adds 5 bias-free zero-initialized linear projections (``card_in(32->d)``, ``creature_in(8->d)``,
    ``power_in(16->d)``, ``global_in(44->d)``, ``global_post(44->d)``) via independent residual additions
    without modifying legacy ``ClassMech`` / ``TacticalMech`` or widening any existing GEMM reduction dimension.
    """

    zero_init_param_names: tuple[str, ...] = (
        "card_in.weight",
        "creature_in.weight",
        "power_in.weight",
        "global_in.weight",
        "global_post.weight",
    )

    watcher_card_table: Tensor
    _card_is_attack: Tensor
    watcher_power_table: Tensor
    _deck_cols_idx: Tensor
    _seat_cols: Tensor
    _turn_cols: Tensor

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_model: int, init_std: float = 0.02) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_card_rows = layout.regions["card"][1]
        self.n_power_rows = layout.regions["power"][1]
        vocab = None if catalog is None else catalog.vocab

        c_tbl, c_is_atk = build_watcher_card_table(catalog, self.n_card_rows)
        pw_tbl = build_watcher_power_table(vocab, self.n_power_rows)
        self.register_buffer("watcher_card_table", torch.from_numpy(c_tbl), persistent=False)
        self.register_buffer("_card_is_attack", torch.from_numpy(c_is_atk), persistent=False)
        self.register_buffer("watcher_power_table", torch.from_numpy(pw_tbl), persistent=False)
        self.register_buffer(
            "_deck_cols_idx", torch.tensor(WATCHER_DECK_DENSITY_COLS, dtype=torch.long), persistent=False
        )

        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer(
            "_seat_cols", torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "_turn_cols",
            torch.tensor(self._mech_slots.turn_cols_tuple, dtype=torch.long)
            if self._mech_slots.has_turn
            else torch.empty(0, dtype=torch.long),
            persistent=False,
        )

        # Vocab IDs (gracefully -1 on vocabs without Watcher entries)
        self._id_char_watcher = _opt_id(vocab, "character", "WATCHER")

        # Stances & Watcher player powers
        self._id_wrath = _opt_id(vocab, "power", "WRATH")
        self._id_calm = _opt_id(vocab, "power", "CALM")
        self._id_divinity = _opt_id(vocab, "power", "DIVINITY")
        self._id_foreseen = _opt_id(vocab, "power", "FORESEEN")
        self._id_mantra = _opt_id(vocab, "power", "MANTRA")
        self._id_end_turn_death = _opt_id(vocab, "power", "END_TURN_DEATH_POWER")
        self._id_cannot_change = _opt_id(vocab, "power", "CANNOT_CHANGE_STANCE_POWER")
        self._id_mental_fortress = _opt_id(vocab, "power", "MENTAL_FORTRESS_POWER")
        self._id_rushdown = _opt_id(vocab, "power", "RUSHDOWN_POWER")
        self._id_like_water = _opt_id(vocab, "power", "LIKE_WATER_POWER")
        self._id_nirvana = _opt_id(vocab, "power", "NIRVANA_POWER")
        self._id_omega = _opt_id(vocab, "power", "OMEGA_POWER")
        self._id_devotion = _opt_id(vocab, "power", "DEVOTION_POWER")
        self._id_establishment = _opt_id(vocab, "power", "ESTABLISHMENT_POWER")
        self._id_simmering_fury = _opt_id(vocab, "power", "SIMMERING_FURY_POWER")
        self._id_extra_turn = _opt_id(vocab, "power", "WATCHER_EXTRA_TURN_POWER")
        self._id_vigor = _opt_id(vocab, "power", "VIGOR_POWER")
        self._id_free_attack = _opt_id(vocab, "power", "FREE_ATTACK_POWER")

        # Enemy powers
        self._id_mark = _opt_id(vocab, "power", "MARK_POWER")
        self._id_block_return = _opt_id(vocab, "power", "BLOCK_RETURN_POWER")

        # Specific Watcher cards
        self._id_judgment = _opt_id(vocab, "card", "WATCHER_JUDGMENT")
        self._id_lesson_learned = _opt_id(vocab, "card", "WATCHER_LESSON_LEARNED")
        self._id_miracle = _opt_id(vocab, "card", "WATCHER_MIRACLE")
        self._id_pressure_points = _opt_id(vocab, "card", "WATCHER_PRESSURE_POINTS")
        self._id_prostrate = _opt_id(vocab, "card", "WATCHER_PROSTRATE")
        self._id_pray = _opt_id(vocab, "card", "WATCHER_PRAY")
        self._id_worship = _opt_id(vocab, "card", "WATCHER_WORSHIP")

        # Watcher relics & potions
        self._id_violet_lotus = _opt_id(vocab, "relic", "VIOLET_LOTUS")
        self._id_damaru = _opt_id(vocab, "relic", "DAMARU")
        self._id_stance_pot = _opt_id(vocab, "potion", "STANCE_POTION")
        self._id_ambrosia_pot = _opt_id(vocab, "potion", "AMBROSIA")
        self._id_miracle_pot = _opt_id(vocab, "potion", "BOTTLED_MIRACLE")

        # Raw slot indices from TokenLayout
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._s_char = layout.slot(Ent.SEAT, SeatCol.CHARACTER_ID)
        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)
        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)
        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._pt_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)

        # 5 zero-initialized bias-free linear output projections
        self.card_in = nn.Linear(WATCHER_CARD_IN_DIM, d_model, bias=False)
        self.creature_in = nn.Linear(WATCHER_CREATURE_IN_DIM, d_model, bias=False)
        self.power_in = nn.Linear(WATCHER_POWER_IN_DIM, d_model, bias=False)
        self.global_in = nn.Linear(WATCHER_GLOBAL_IN_DIM, d_model, bias=False)
        self.global_post = nn.Linear(WATCHER_GLOBAL_IN_DIM, d_model, bias=False)
        self.reset_deterministic(init_std)

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        init = watcher_mech_init(self.d_model, init_std)
        with torch.no_grad():
            self.card_in.weight.copy_(init["card_in.weight"])
            self.creature_in.weight.copy_(init["creature_in.weight"])
            self.power_in.weight.copy_(init["power_in.weight"])
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    def extract_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        *,
        shared: MechShared | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Extract no-grad float32 features ``(card_feat (M, 32), cr_feat (M, 8), pw_feat (M, 16), g_feat (B, 44))``.

        Static tensor shapes, zero ``.item()``, zero dynamic control flow (``torch.compile(fullgraph=True)``
        and CUDA Graph safe).
        """
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._mech_slots,
                    self._seat_cols,
                    self._turn_cols if self._mech_slots.has_turn else None,
                    None,
                    types,
                    raw,
                    rel,
                    dest,
                    B,
                    T,
                    need_relic=False,
                    need_class=True,
                    need_tactical=False,
                )
            assert shared.is_enemy_alive is not None and shared.cr_hp is not None and shared.cr_block is not None
            assert shared.is_pow is not None and shared.pw_on_p is not None and shared.pw_on_e is not None
            assert shared.is_card is not None and shared.c_in_hand is not None and shared.p_usable is not None

            dev = shared.dev
            BT = shared.BT
            M = shared.M
            sink_b = shared.sink_b
            sink_bt = shared.sink_bt
            sink_b_rows = shared.sink_b_rows
            sink_bt_rows = shared.sink_bt_rows
            tok_ok = shared.tok_ok
            b_tok = shared.b_tok
            tok_idx_clamped = shared.tok_idx_clamped
            act_seat_of_tok = shared.act_seat_of_tok

            # ---- 1. In-combat flag, Watcher seat flag, Watcher relics & potions (one spread-sink scatter) ----
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            is_watcher_seat = (
                shared.is_act_seat
                & (raw[:, self._s_char] == self._id_char_watcher)
                & (self._id_char_watcher > 0)
            )
            r_id = raw[:, self._r_id]
            is_violet_lotus = shared.is_rel_own & (r_id == self._id_violet_lotus) & (self._id_violet_lotus > 0)
            is_damaru = shared.is_rel_own & (r_id == self._id_damaru) & (self._id_damaru > 0)
            pt_id = raw[:, self._pt_id]
            is_w_pot = shared.p_usable & (
                ((pt_id == self._id_stance_pot) & (self._id_stance_pot > 0))
                | ((pt_id == self._id_ambrosia_pot) & (self._id_ambrosia_pot > 0))
                | ((pt_id == self._id_miracle_pot) & (self._id_miracle_pot > 0))
            )
            meta_vals = torch.stack(
                [
                    torch.where(is_glob, (raw[:, self._g_in_combat] > 0).float(), 0.0),
                    is_watcher_seat.float(),
                    is_violet_lotus.float(),
                    is_damaru.float(),
                    is_w_pot.float(),
                ],
                dim=1,
            )
            meta_b = torch.zeros((B + sink_b, 5), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_glob | is_watcher_seat | is_violet_lotus | is_damaru | is_w_pot, b_tok, sink_b_rows),
                meta_vals,
            )[:B]
            in_combat_b = meta_b[:, 0] > 0.5
            in_combat_tok = in_combat_b[b_tok]
            watcher_seat_b = meta_b[:, 1] > 0.5
            has_violet_lotus_b = (meta_b[:, 2] > 0.5).float()
            has_damaru_b = (meta_b[:, 3] > 0.5).float()
            has_w_pot_b = (meta_b[:, 4] > 0.5).float()

            # ---- 2. Ent.POWER static 14-dim + live 2-dim + acting-player Watcher powers (B, 18) ----
            is_pow = shared.is_pow
            pw_pid_raw = raw[:, self._pw_pid]
            pw_pid_idx = torch.where(is_pow, pw_pid_raw.long(), 0).clamp(0, self.n_power_rows - 1)
            pw_amt = raw[:, self._pw_amt].float().clamp_min(0.0)
            pw_static = self.watcher_power_table[pw_pid_idx] * is_pow.float().unsqueeze(-1)  # (M, 14)

            is_mantra_row = is_pow & (pw_pid_raw == self._id_mantra) & (self._id_mantra > 0)
            pw_live = torch.stack(
                [
                    (is_mantra_row & (pw_amt >= 6.0)).float(),
                    torch.where(is_mantra_row, (pw_amt * 0.1).clamp(0.0, 1.0), 0.0),
                ],
                dim=1,
            )  # (M, 2)
            pw_feat = torch.cat([pw_static, pw_live], dim=1)  # (M, 16)

            pw_on_p = shared.pw_on_p
            pw_p_vals = torch.stack(
                [
                    ((pw_pid_raw == self._id_wrath) & (self._id_wrath > 0)).float(),                             # 0
                    ((pw_pid_raw == self._id_calm) & (self._id_calm > 0)).float(),                               # 1
                    ((pw_pid_raw == self._id_divinity) & (self._id_divinity > 0)).float(),                       # 2
                    ((pw_pid_raw == self._id_foreseen) & (self._id_foreseen > 0)).float(),                       # 3
                    torch.where((pw_pid_raw == self._id_mantra) & (self._id_mantra > 0), pw_amt, 0.0),           # 4
                    ((pw_pid_raw == self._id_end_turn_death) & (self._id_end_turn_death > 0)).float(),           # 5
                    ((pw_pid_raw == self._id_cannot_change) & (self._id_cannot_change > 0)).float(),             # 6
                    torch.where((pw_pid_raw == self._id_mental_fortress) & (self._id_mental_fortress > 0), pw_amt, 0.0),  # 7
                    torch.where((pw_pid_raw == self._id_rushdown) & (self._id_rushdown > 0), pw_amt, 0.0),       # 8
                    torch.where((pw_pid_raw == self._id_like_water) & (self._id_like_water > 0), pw_amt, 0.0),   # 9
                    torch.where((pw_pid_raw == self._id_nirvana) & (self._id_nirvana > 0), pw_amt, 0.0),         # 10
                    torch.where((pw_pid_raw == self._id_omega) & (self._id_omega > 0), pw_amt, 0.0),             # 11
                    torch.where((pw_pid_raw == self._id_devotion) & (self._id_devotion > 0), pw_amt, 0.0),       # 12
                    torch.where((pw_pid_raw == self._id_establishment) & (self._id_establishment > 0), pw_amt, 0.0),  # 13
                    torch.where((pw_pid_raw == self._id_simmering_fury) & (self._id_simmering_fury > 0), pw_amt, 0.0),  # 14
                    ((pw_pid_raw == self._id_extra_turn) & (self._id_extra_turn > 0)).float(),                   # 15
                    torch.where((pw_pid_raw == self._id_vigor) & (self._id_vigor > 0), pw_amt, 0.0),             # 16
                    torch.where((pw_pid_raw == self._id_free_attack) & (self._id_free_attack > 0), pw_amt, 0.0), # 17
                ],
                dim=1,
            )
            pw_p_b = torch.zeros((B + sink_b, 18), device=dev, dtype=torch.float32).index_add(
                0, torch.where(pw_on_p, shared.rel0_b, sink_b_rows), pw_p_vals
            )[:B]
            in_wrath_b = pw_p_b[:, 0] > 0.5
            in_calm_b = pw_p_b[:, 1] > 0.5
            in_divinity_b = pw_p_b[:, 2] > 0.5
            in_foreseen_b = pw_p_b[:, 3] > 0.5
            mantra_b = pw_p_b[:, 4]
            end_turn_death_b = pw_p_b[:, 5] > 0.5
            cannot_change_b = pw_p_b[:, 6] > 0.5
            mental_fortress_b = pw_p_b[:, 7]
            rushdown_b = pw_p_b[:, 8]
            like_water_b = pw_p_b[:, 9]
            nirvana_b = pw_p_b[:, 10]
            omega_b = pw_p_b[:, 11]
            devotion_b = pw_p_b[:, 12]
            establishment_b = pw_p_b[:, 13]
            simmering_fury_b = pw_p_b[:, 14]
            extra_turn_b = pw_p_b[:, 15] > 0.5
            vigor_b = pw_p_b[:, 16]
            free_atk_b = pw_p_b[:, 17]

            has_watcher_pw_b = (pw_p_b[:, :16].sum(dim=1) > 0.5)

            # ---- 3. Enemy Mark & BlockReturn powers -> per-creature (BT, 2) ----
            is_mark_e = shared.pw_on_e & (pw_pid_raw == self._id_mark) & (self._id_mark > 0)
            is_blkret_e = shared.pw_on_e & (pw_pid_raw == self._id_block_return) & (self._id_block_return > 0)
            e_pw_vals = torch.stack(
                [
                    torch.where(is_mark_e, pw_amt, 0.0),
                    torch.where(is_blkret_e, pw_amt, 0.0),
                ],
                dim=1,
            )
            e_pw_tok = torch.zeros((BT + 1 + sink_bt, 2), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_mark_e | is_blkret_e, shared.rel0_tok, sink_bt_rows),
                e_pw_vals,
            )[:BT]

            # ---- 4. Cards: static 24-dim + deck set-density 12-dim + live hand 8-dim ----
            is_card = shared.is_card
            cid = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
            c_static = self.watcher_card_table[cid] * is_card.float().unsqueeze(-1)  # (M, 24)
            c_is_atk = is_card & self._card_is_attack[cid]
            c_zone = raw[:, self._c_zone]
            c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
            c_own_seat = is_card & (raw[:, self._c_seat] == act_seat_of_tok)

            in_combat_pile = (c_zone >= int(Zone.HAND)) & (c_zone <= int(Zone.PLAY))
            in_deck_pile = c_zone == int(Zone.DECK)
            is_deck_card = c_own_seat & torch.where(in_combat_tok, in_combat_pile, in_deck_pile)
            deck_vals = c_static.index_select(1, self._deck_cols_idx) * (c_cnt * is_deck_card.float()).unsqueeze(-1)

            c_in_hand = shared.c_in_hand & in_combat_tok
            hflags = raw[:, self._c_hflags]
            c_can_play = c_in_hand & ((hflags & int(HandFlag.CAN_PLAY)) != 0)
            c_glow_gold = c_in_hand & ((hflags & int(HandFlag.GLOW_GOLD)) != 0)

            c_wrath = c_static[:, W_ENTER_WRATH] > 0.5
            c_calm = c_static[:, W_ENTER_CALM] > 0.5
            c_exit = c_static[:, W_EXIT_STANCE] > 0.5
            c_div = c_static[:, W_ENTER_DIVINITY] > 0.5
            c_mantra = c_static[:, W_MANTRA_GEN] > 0.5
            c_end_turn = c_static[:, W_END_TURN_CARD] > 0.5
            c_has_any_watcher = c_static.sum(dim=1) > 0.5

            c_is_judgment = c_can_play & (cid == self._id_judgment) & (self._id_judgment > 0)
            c_is_lesson = c_can_play & (cid == self._id_lesson_learned) & (self._id_lesson_learned > 0)
            c_is_miracle = c_can_play & (cid == self._id_miracle) & (self._id_miracle > 0)
            c_is_pp = c_can_play & (cid == self._id_pressure_points) & (self._id_pressure_points > 0)

            # Estimated base Mantra gain for hand cards to detect immediate Divinity threshold crossing (>= 10)
            c_mantra_gain = torch.where(
                (cid == self._id_worship) & (self._id_worship > 0),
                5.0,
                torch.where(
                    (cid == self._id_pray) & (self._id_pray > 0),
                    3.0,
                    torch.where((cid == self._id_prostrate) & (self._id_prostrate > 0), 2.0, 0.0),
                ),
            )

            # Single fused batch scatter: deck (12) + hand playability & watcher presence (10) = 22 cols
            tok_b_vals = torch.cat(
                [
                    deck_vals,                                                       # 0..11
                    (c_can_play & c_wrath).float().unsqueeze(1),                     # 12
                    (c_can_play & c_calm).float().unsqueeze(1),                      # 13
                    (c_can_play & c_exit).float().unsqueeze(1),                      # 14
                    (c_can_play & c_div).float().unsqueeze(1),                       # 15
                    (c_can_play & c_mantra).float().unsqueeze(1),                    # 16
                    c_is_judgment.float().unsqueeze(1),                              # 17
                    c_is_lesson.float().unsqueeze(1),                                # 18
                    c_is_miracle.float().unsqueeze(1),                               # 19
                    c_is_pp.float().unsqueeze(1),                                    # 20
                    (is_deck_card & c_has_any_watcher).float().unsqueeze(1),         # 21
                ],
                dim=1,
            )
            tok_b_buf = torch.zeros((B + sink_b, 22), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_deck_card | c_in_hand, b_tok, sink_b_rows),
                tok_b_vals,
            )[:B]
            deck_feat_b = _symlog(tok_b_buf[:, 0:12])  # (B, 12)
            has_play_wrath_b = tok_b_buf[:, 12] > 0.5
            has_play_calm_b = tok_b_buf[:, 13] > 0.5
            has_play_exit_b = tok_b_buf[:, 14] > 0.5
            has_play_div_b = tok_b_buf[:, 15] > 0.5
            has_play_mantra_b = tok_b_buf[:, 16] > 0.5
            has_play_judgment_b = tok_b_buf[:, 17] > 0.5
            has_play_lesson_b = tok_b_buf[:, 18] > 0.5
            has_play_miracle_b = tok_b_buf[:, 19] > 0.5
            has_play_pp_b = tok_b_buf[:, 20] > 0.5
            has_watcher_deck_b = tok_b_buf[:, 21] > 0.5

            # Watcher presence gate for zero non-Watcher leakage
            is_watcher_b = (
                watcher_seat_b
                | has_watcher_pw_b
                | has_watcher_deck_b
                | (has_violet_lotus_b > 0.5)
                | (has_damaru_b > 0.5)
                | (has_w_pot_b > 0.5)
            )
            w_combat_f = (in_combat_b & is_watcher_b).float()
            w_combat_tok = (in_combat_b & is_watcher_b)[b_tok]

            # 8 live per-card channels [24..31] on Ent.CARD (zero outside Watcher combat hand)
            in_wrath_tok = in_wrath_b[b_tok]
            in_calm_tok = in_calm_b[b_tok]
            in_div_tok = in_divinity_b[b_tok]
            in_any_stance_tok = in_wrath_tok | in_calm_tok | in_div_tok | in_foreseen_b[b_tok]
            cannot_change_tok = cannot_change_b[b_tok]
            mantra_tok = mantra_b[b_tok]
            atk_boost_tok = in_wrath_tok | in_div_tok | (vigor_b[b_tok] > 0.0) | (free_atk_b[b_tok] > 0.0)

            c_will_change_stance = (
                c_can_play
                & (~cannot_change_tok)
                & (
                    (c_wrath & (~in_wrath_tok))
                    | (c_calm & (~in_calm_tok))
                    | (c_exit & in_any_stance_tok)
                    | (c_div & (~in_div_tok))
                )
            )
            c_will_exit_calm = (
                c_can_play & in_calm_tok & (~cannot_change_tok) & (c_wrath | c_exit | c_div)
            )
            c_will_enter_wrath = c_can_play & (~cannot_change_tok) & c_wrath & (~in_wrath_tok)
            c_will_exit_wrath = c_can_play & (~cannot_change_tok) & in_wrath_tok & (c_calm | c_exit | c_div)
            c_triggers_div = (
                c_can_play
                & (~cannot_change_tok)
                & (~in_div_tok)
                & (c_div | ((c_mantra_gain > 0.0) & ((mantra_tok + c_mantra_gain) >= 10.0)))
            )

            card_live = torch.stack(
                [
                    c_will_change_stance.float(),                                   # 24
                    c_will_exit_calm.float(),                                       # 25
                    c_will_enter_wrath.float(),                                     # 26
                    c_will_exit_wrath.float(),                                      # 27
                    c_triggers_div.float(),                                         # 28
                    (c_can_play & c_end_turn).float(),                              # 29
                    (c_glow_gold & w_combat_tok).float(),                           # 30
                    (c_in_hand & c_is_atk & atk_boost_tok & w_combat_tok).float(),  # 31
                ],
                dim=1,
            )  # (M, 8)
            card_feat = torch.cat([c_static, card_live], dim=1)  # (M, 32)

            # ---- 5. Ent.CREATURE 8-dim Watcher tactical enemy features ----
            is_enemy_active = shared.is_enemy_alive & w_combat_tok
            cr_hp = shared.cr_hp
            cr_blk = shared.cr_block
            cr_mark = e_pw_tok[tok_idx_clamped, 0]
            cr_blkret = e_pw_tok[tok_idx_clamped, 1]

            cr_has_mark = is_enemy_active & (cr_mark > 0.0)
            cr_mark_lethal = cr_has_mark & (cr_mark >= cr_hp)
            cr_mark_pp_lethal = is_enemy_active & ((cr_mark + 8.0) >= cr_hp) & has_play_pp_b[b_tok]
            cr_has_blkret = is_enemy_active & (cr_blkret > 0.0)
            cr_judgment_kill = is_enemy_active & (cr_hp <= 30.0) & has_play_judgment_b[b_tok]
            cr_lesson_fatal = is_enemy_active & ((cr_hp + cr_blk) <= 20.0) & has_play_lesson_b[b_tok]

            cr_feat = torch.stack(
                [
                    cr_has_mark.float(),
                    torch.where(cr_has_mark, _symlog(cr_mark), 0.0),
                    cr_mark_lethal.float(),
                    cr_mark_pp_lethal.float(),
                    cr_has_blkret.float(),
                    torch.where(cr_has_blkret, _symlog(cr_blkret), 0.0),
                    cr_judgment_kill.float(),
                    cr_lesson_fatal.float(),
                ],
                dim=1,
            )  # (M, 8)

            # ---- 6. Ent.GLOBAL 32-dim live Watcher combat state [12..43] (strictly 0 outside Watcher combat) ----
            seat_hp = shared.seat_b[:, S_HP].clamp_min(0.0)
            seat_blk = shared.seat_b[:, S_BLOCK].clamp_min(0.0)
            seat_en = shared.seat_b[:, S_ENERGY].clamp_min(0.0)
            if shared.turn_b is not None:
                incoming_b = shared.turn_b[:, 0].clamp_min(0.0)
                hp_loss_now_b = shared.turn_b[:, 3].clamp_min(0.0)
            else:
                incoming_b = torch.zeros(B, device=dev, dtype=torch.float32)
                hp_loss_now_b = torch.zeros(B, device=dev, dtype=torch.float32)

            in_neutral_b = ~(in_wrath_b | in_calm_b | in_divinity_b | in_foreseen_b)
            calm_refund_b = in_calm_b.float() * (2.0 + has_violet_lotus_b)
            eff_energy_b = seat_en + calm_refund_b
            can_change_b = ~cannot_change_b
            has_play_calm_exit_b = in_calm_b & can_change_b & (has_play_wrath_b | has_play_exit_b | has_play_div_b)
            can_exit_wrath_safely_b = in_wrath_b & can_change_b & (has_play_calm_b | has_play_exit_b | has_play_div_b)

            wrath_unblocked_b = in_wrath_b & (incoming_b > seat_blk)
            wrath_lethal_now_b = in_wrath_b & (hp_loss_now_b >= seat_hp) & (seat_hp > 0.0)
            enter_wrath_lethal_b = (~in_wrath_b) & (incoming_b > 0.0) & ((2.0 * incoming_b) >= (seat_blk + seat_hp))

            mantra_frac_b = (mantra_b * 0.1).clamp(0.0, 1.0)
            mantra_gap_b = torch.where(mantra_b > 0.0, ((10.0 - mantra_b) * 0.1).clamp(0.0, 1.0), 0.0)
            mantra_half_b = (mantra_b >= 5.0) & (mantra_b < 10.0)

            combat_feat_b = torch.stack(
                [
                    in_wrath_b.float(),                                              # 12
                    in_calm_b.float(),                                               # 13
                    in_divinity_b.float(),                                           # 14
                    in_foreseen_b.float(),                                           # 15
                    in_neutral_b.float(),                                            # 16
                    calm_refund_b * 0.25,                                            # 17
                    (eff_energy_b * 0.2).clamp(0.0, 4.0),                            # 18
                    has_play_wrath_b.float(),                                        # 19
                    has_play_calm_b.float(),                                         # 20
                    has_play_exit_b.float(),                                         # 21
                    has_play_calm_exit_b.float(),                                    # 22
                    can_exit_wrath_safely_b.float(),                                 # 23
                    wrath_unblocked_b.float(),                                       # 24
                    wrath_lethal_now_b.float(),                                      # 25
                    enter_wrath_lethal_b.float(),                                    # 26
                    end_turn_death_b.float(),                                        # 27
                    cannot_change_b.float(),                                         # 28
                    mantra_frac_b,                                                   # 29
                    mantra_gap_b,                                                    # 30
                    mantra_half_b.float(),                                           # 31
                    (has_play_mantra_b & (mantra_b > 0.0)).float(),                  # 32
                    _symlog(mental_fortress_b),                                      # 33
                    _symlog(rushdown_b),                                             # 34
                    _symlog(like_water_b),                                           # 35
                    (in_calm_b & (like_water_b > 0.0)).float(),                      # 36
                    _symlog(nirvana_b),                                              # 37
                    _symlog(omega_b),                                                # 38
                    _symlog(devotion_b + has_damaru_b),                              # 39
                    _symlog(establishment_b),                                        # 40
                    (simmering_fury_b > 0.0).float(),                                # 41
                    (has_play_miracle_b | (free_atk_b > 0.0) | (vigor_b > 0.0)).float(),  # 42
                    ((has_w_pot_b > 0.5) | extra_turn_b).float(),                    # 43
                ],
                dim=1,
            ) * w_combat_f.unsqueeze(1)  # (B, 32)

            g_feat = torch.cat([deck_feat_b, combat_feat_b], dim=1)  # (B, 44)
            return card_feat, cr_feat, pw_feat, g_feat

    def project_features(
        self,
        card_feat: Tensor,
        cr_feat: Tensor,
        pw_feat: Tensor,
        g_feat: Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project extracted Watcher mechanism features into ``(ent_delta, g_pre_delta, g_post_delta)``."""
        # card_feat (Ent.CARD), cr_feat (Ent.CREATURE), pw_feat (Ent.POWER) are strictly disjoint rows -> one fused GEMM.
        ent_delta = F.linear(
            torch.cat([card_feat, cr_feat, pw_feat], dim=1).to(out_dtype),
            torch.cat([self.card_in.weight, self.creature_in.weight, self.power_in.weight], dim=1).to(out_dtype),
        )
        g_dt = g_feat.to(out_dtype)
        g_pre_delta = F.linear(g_dt, self.global_in.weight.to(out_dtype))
        g_post_delta = F.linear(g_dt, self.global_post.weight.to(out_dtype))
        return ent_delta, g_pre_delta, g_post_delta

    def forward(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        shared: MechShared | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(ent_delta (M, d), g_pre_delta (B, d), g_post_delta (B, d))`` in ``out_dtype``."""
        card_feat, cr_feat, pw_feat, g_feat = self.extract_features(types, raw, rel, dest, B, T, shared=shared)
        return self.project_features(card_feat, cr_feat, pw_feat, g_feat, out_dtype)
