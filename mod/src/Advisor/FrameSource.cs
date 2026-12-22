using System;
using System.Collections.Generic;
using System.IO;
using MegaCrit.Sts2.Core.Models;
using SpireAdvisor.Game;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Vocab;

namespace SpireAdvisor.Advisor;

/// <summary>
/// The host's observation encoder (HostSrc) with the vocabulary the checkpoint was trained on and the RESET flags of
/// training (795 = AUTO_SINGLE | MAP_IN_COMBAT | UPGRADE_PREVIEWS | TARGET_PREVIEWS | FORECAST | CALC, TEAM view).
/// Compatible with BaseLib and other content/localization mods: extra modded models, DynamicVars, and localization keys
/// are logged as diagnostics and safely mapped to &lt;UNK&gt; at runtime instead of aborting startup.
/// </summary>
public sealed class FrameSource
{
    public const int ResetFlags = 795;
    public const int Calc6r4ResetFlags = 134216475;
    public const int Calc6r6ResetFlags = 268434203;

    /// <summary>
    /// Bitmask of all single-seat RESET flags supported by this encoder (v1..Calc6r6, including bit 27 = Calc6r6Truth).
    /// </summary>
    public const int SupportedResetFlagsMask =
        0x3F
        | ResetFlag.Forecast
        | ResetFlag.Calc
        | ResetFlag.KnownDrawPositions
        | ResetFlag.StructuredRefs
        | ResetFlag.PublicInputsV2
        | ResetFlag.CalcTainted
        | ResetFlag.CalcWitheringPresence
        | ResetFlag.CalcSteamEruption
        | ResetFlag.CalcFoolDoubleBlock
        | ResetFlag.CalcFoolStretchOnce
        | ResetFlag.CalcReplayPowers
        | ResetFlag.CalcOnceModifiers
        | ResetFlag.CalcBlockAndLethalGuards
        | ResetFlag.CalcNecroRegentTruth
        | ResetFlag.CalcClassTruthMisc
        | ResetFlag.Calc4Truth
        | ResetFlag.Calc5Truth
        | ResetFlag.Calc6Truth
        | ResetFlag.Calc6r6Truth
        | ResetFlag.EmitHiddenPowers;

    private const int VocabHashV01140 = -2099757099; // 0x82D83FD5
    private const int VocabHashV01131 = -1205581798; // 0xB824481A
    private const int VocabHashV01130 = 1201051404;  // 0x4796970C

    private sealed class VocabProfile
    {
        public readonly string Dir;
        public readonly VocabSet Vocab;
        public readonly int CatalogHash;
        public readonly string LocPath;
        public readonly Templates Templates;
        public readonly ObsEncoder Encoder;
        public readonly ObsEncoder ClassProvider;

        public VocabProfile(string dir, VocabSet vocab, int catalogHash, string locPath, Templates tpl, ObsEncoder encoder, ObsEncoder classProvider)
        {
            Dir = dir;
            Vocab = vocab;
            CatalogHash = catalogHash;
            LocPath = locPath;
            Templates = tpl;
            Encoder = encoder;
            ClassProvider = classProvider;
        }
    }

    private readonly string _rootVocabDir;
    private readonly string _defaultLocPath;
    private readonly VocabProfile _defaultProfile;
    private readonly Dictionary<int, VocabProfile> _profiles = new Dictionary<int, VocabProfile>();
    private VocabProfile _active;

    public VocabSet Vocab => _active.Vocab;
    public int CatalogHash => _active.CatalogHash;
    public ObsEncoder Encoder => _active.Encoder;
    public ObsEncoder ClassProvider => _active.ClassProvider;

    public int CurrentResetFlags { get; private set; } = ResetFlags;
    public int EffectiveResetFlags { get; private set; } = ResetFlags;

    /// <summary>Non-empty if the running game version differs from the vocabulary's trained game version.</summary>
    public readonly string VersionWarning = "";

    /// <summary>Number of non-vanilla models detected in ModelDb.All (from BaseLib / other content mods).</summary>
    public readonly int ModdedModelCount;

    /// <summary>True when the Watcher modded character is loaded in ModelDb.</summary>
    public readonly bool HasWatcherMod;

    public FrameSource(string vocabDir, string gameVersion)
    {
        _rootVocabDir = vocabDir;
        _defaultLocPath = Path.Combine(vocabDir, "fair-localization-eng.json");
        EffectiveResetFlags = SanitizeResetFlags(ResetFlags);
        _defaultProfile = LoadProfile(vocabDir, EffectiveResetFlags);
        _active = _defaultProfile;
        _profiles[_defaultProfile.Vocab.Hash] = _defaultProfile;

        if (!string.IsNullOrEmpty(gameVersion) && !string.Equals(Vocab.GameVersion, gameVersion, StringComparison.OrdinalIgnoreCase))
        {
            VersionWarning = $"vocab {Vocab.GameVersion} != game {gameVersion}";
            Log.Warn($"vocabulary {Path.Combine(vocabDir, "vocab.json")} is for game {Vocab.GameVersion}, running game is {gameVersion}; continuing in compatibility mode (unknown entries will encode as <UNK>)");
        }

        LoadExtraProfiles(vocabDir, EffectiveResetFlags);
        ApplyProfileLocalization(_active);

        HasWatcherMod = DetectWatcherMod();
        ModdedModelCount = InspectModdedModels();
        if (HasWatcherMod)
        {
            Log.Info($"Watcher mod detected in ModelDb; loaded {_profiles.Count} vocabulary profile(s)");
        }
    }

    private VocabProfile LoadProfile(string dir, int effectiveResetFlags)
    {
        string vp = Path.Combine(dir, "vocab.json");
        string cp = Path.Combine(dir, "catalog.json");
        VocabSet vocab = VocabSet.FromJson(CanonicalJson.ParseFile(vp));
        object? catalog = CanonicalJson.ParseFile(cp);
        int catalogHash = CanonicalJson.Hash(catalog);
        if (catalog is not JObj root || !root.TryGetValue("vocab_hash", out object? vh) || vh == null || unchecked((int)Convert.ToInt64(vh)) != vocab.Hash)
        {
            throw new InvalidOperationException($"catalog {cp} does not belong to vocabulary 0x{unchecked((uint)vocab.Hash):X8}");
        }
        string localLoc = Path.Combine(dir, "fair-localization-eng.json");
        string locPath = File.Exists(localLoc) ? localLoc : _defaultLocPath;
        Templates tpl = new Templates();
        ObsEncoder enc = new ObsEncoder(vocab, tpl) { CatalogHash = catalogHash, Options = EncoderOptions.FromResetFlags(effectiveResetFlags, 0, -1) };
        ObsEncoder cls = new ObsEncoder(vocab, tpl) { CatalogHash = catalogHash };
        return new VocabProfile(dir, vocab, catalogHash, locPath, tpl, enc, cls);
    }

    private void LoadExtraProfiles(string vocabDir, int effectiveResetFlags)
    {
        try
        {
            if (!Directory.Exists(vocabDir))
            {
                return;
            }
            string[] subdirs = Directory.GetDirectories(vocabDir);
            Array.Sort(subdirs, StringComparer.OrdinalIgnoreCase);
            foreach (string sub in subdirs)
            {
                string vp = Path.Combine(sub, "vocab.json");
                string cp = Path.Combine(sub, "catalog.json");
                if (!File.Exists(vp) || !File.Exists(cp))
                {
                    continue;
                }
                try
                {
                    VocabProfile prof = LoadProfile(sub, effectiveResetFlags);
                    if (!_profiles.ContainsKey(prof.Vocab.Hash))
                    {
                        _profiles[prof.Vocab.Hash] = prof;
                        Log.Info($"registered extra vocabulary 0x{unchecked((uint)prof.Vocab.Hash):X8} (catalog 0x{unchecked((uint)prof.CatalogHash):X8}) from {sub}");
                    }
                }
                catch (Exception ex)
                {
                    Log.Warn($"skipped extra vocabulary in {sub}: {ex.Message}");
                }
            }
        }
        catch (Exception ex)
        {
            Log.Warn("extra vocabulary scan failed: " + ex.Message);
        }
    }

    private static void ApplyProfileLocalization(VocabProfile profile)
    {
        int engEntries = LocText.LoadEnglishBaseline(profile.LocPath);
        profile.Templates.ClearCache();
        if (engEntries > 0)
        {
            Log.Info($"LocText loaded {engEntries} English baseline entries from {profile.LocPath}");
        }
        else
        {
            Log.Warn($"LocText English baseline not loaded ({profile.LocPath}); falling back to live LocManager");
        }
    }

    private static bool DetectWatcherMod()
    {
        try
        {
            foreach (AbstractModel m in ModelDb.All)
            {
                ModelId? id = m?.Id;
                if (id != null && id.Category == "CHARACTER" && string.Equals(id.Entry, "WATCHER", StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }
        catch { }
        return false;
    }

    private VocabProfile? ResolveProfile(int vocabHash)
    {
        if (_profiles.TryGetValue(vocabHash, out VocabProfile? exact))
        {
            return exact;
        }
        if (IsVanillaCompatibleHash(vocabHash) && IsVanillaCompatibleHash(_defaultProfile.Vocab.Hash))
        {
            return _defaultProfile;
        }
        return null;
    }

    private static bool IsVanillaCompatibleHash(int hash) =>
        hash == VocabHashV01140 || hash == VocabHashV01131 || hash == VocabHashV01130;

    public bool HasVocabHash(int vocabHash) => ResolveProfile(vocabHash) != null;

    /// <summary>
    /// Dynamically switches the active observation encoder vocabulary &amp; English localization baseline to match
    /// the server's loaded checkpoint (e.g. vanilla v0.114.0 vs modded Watcher vocab). Returns true if switched.
    /// </summary>
    public bool SetVocabHash(int vocabHash)
    {
        if (vocabHash == 0)
        {
            return false;
        }
        VocabProfile? target = ResolveProfile(vocabHash);
        if (target == null || ReferenceEquals(target, _active))
        {
            return false;
        }
        _active = target;
        _active.Encoder.Options = EncoderOptions.FromResetFlags(EffectiveResetFlags, 0, -1);
        ApplyProfileLocalization(_active);
        Log.Info($"switched active vocabulary -> 0x{unchecked((uint)_active.Vocab.Hash):X8} (catalog 0x{unchecked((uint)_active.CatalogHash):X8}, dir={_active.Dir})");
        return true;
    }

    /// <summary>
    /// Lightweight, non-fatal scan of ModelDb.All for models added by other mods (never invokes DynamicVars or IL scans,
    /// and never throws). Unknown models/keys safely map to VocabSet.UnkId (1) during frame encoding.
    /// </summary>
    private int InspectModdedModels()
    {
        try
        {
            Dictionary<string, string> gameToVocab = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach ((string vocabCat, string gameCat) in VocabExport.ModelCategories)
            {
                gameToVocab[gameCat] = vocabCat;
            }
            int extraCount = 0;
            List<string> samples = new List<string>(8);
            foreach (AbstractModel m in ModelDb.All)
            {
                ModelId? id = m?.Id;
                if (id == null)
                {
                    continue;
                }
                if (!gameToVocab.TryGetValue(id.Category, out string? vocabCat) || !Vocab.Has(vocabCat))
                {
                    continue;
                }
                if (VocabExport.IsMock(m!))
                {
                    continue;
                }
                if (!Vocab[vocabCat].Index.ContainsKey(id.Entry))
                {
                    extraCount++;
                    if (samples.Count < 8)
                    {
                        samples.Add(vocabCat + ":" + id.Entry);
                    }
                }
            }
            if (extraCount > 0)
            {
                Log.Info($"detected {extraCount} modded model(s) outside base vocabulary (e.g. {string.Join(", ", samples)}); they will safely encode as <UNK>");
            }
            return extraCount;
        }
        catch (Exception e)
        {
            Log.Warn("modded model scan skipped: " + e.Message);
            return 0;
        }
    }

    public uint VocabHash => unchecked((uint)Vocab.Hash);

    /// <summary>
    /// Updates the encoder's RESET flags dynamically to match the active server model (e.g. 795 legacy, 6939
    /// with KnownDrawPositions + StructuredRefs Table 20, 8987 / 15131 with PublicInputsV2 Tables 21-26,
    /// 16775963 with Calc3 truth fixes, 33553179 with Calc4 truth + event STRUCT_REF fixes,
    /// 67107611 with Calc5 Tables 27-29 + ActDominion, 134216475 with Calc6/Calc6r4 Tables 30-31 + Orb/Boss truth,
    /// or 268434203 with Calc6r6 Tables 32-33 + Calc6r5 dynamic/potion + GrabBag/Odds/Tender/Flutter truth).
    /// Returns true if the flags changed.
    /// </summary>
    public static int SanitizeResetFlags(int flags)
    {
        // Keep only defined single-seat flags supported by this encoder (explicitly allowing bit 27 = Calc6r6Truth).
        flags &= SupportedResetFlagsMask;
        // Fail closed: never emit KnownDrawPositions (bit 11) unless all 15 draw-pile hooks installed cleanly.
        if (!DrawKnowledgeTracker.IsFullyInstalled)
        {
            flags &= ~ResetFlag.KnownDrawPositions;
        }
        return flags;
    }

    public bool ApplyResetFlags(int flags) => SetResetFlags(flags);

    public bool SetResetFlags(int flags)
    {
        if (flags <= 0 || flags == CurrentResetFlags)
        {
            return false;
        }
        CurrentResetFlags = flags;
        int effective = SanitizeResetFlags(flags);
        if (effective != flags)
        {
            int strippedUnsupported = flags & ~SupportedResetFlagsMask;
            if (strippedUnsupported != 0)
            {
                Log.Warn($"masking unsupported reset_flags bits 0x{strippedUnsupported:X}: requested={flags}, effective={effective}");
            }
            if (!DrawKnowledgeTracker.IsFullyInstalled && (flags & ResetFlag.KnownDrawPositions) != 0)
            {
                Log.Warn($"DrawKnowledgeTracker not fully installed; masking off KnownDrawPositions (bit 11): requested={flags}, effective={effective}");
            }
        }
        EffectiveResetFlags = effective;
        Encoder.Options = EncoderOptions.FromResetFlags(effective, 0, -1);
        return true;
    }

    /// <summary>Encodes an OBS frame; the bytes are copied (the encoder reuses its buffer).</summary>
    public byte[] Encode(Decision d, int episodeId, int stepId, int autoSteps)
    {
        if (!DrawKnowledgeTracker.IsFullyInstalled)
        {
            Encoder.Options.KnownDrawPositions = false;
            d.Episode?.DrawKnowledge.Clear();
        }
        using (PreviewCloneGuard.Enter(d))
        {
            Encoder.EncodeDecision(d, episodeId, stepId, autoSteps);
        }
        return Encoder.Payload.ToArray();
    }

    /// <summary>A content hash of a frame without the words that change between identical states (episode, step, auto steps, host time).</summary>
    public static ulong ContentHash(byte[] frame)
    {
        ulong h = 14695981039346656037UL;
        for (int i = 0; i < frame.Length; i++)
        {
            int word = i >> 2;
            if (word == Hd.EpisodeId || word == Hd.StepId || word == Hd.AutoSteps || word == Hd.HostUs)
            {
                continue;
            }
            h ^= frame[i];
            h *= 1099511628211UL;
        }
        return h;
    }
}
