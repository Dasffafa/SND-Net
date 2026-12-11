import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.utils.JsonReader;
import com.badlogic.gdx.utils.JsonValue;
import com.tann.dice.gameplay.battleTest.Difficulty;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.EntSize;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.Monster;
import com.tann.dice.gameplay.content.ent.die.Die;
import com.tann.dice.gameplay.content.ent.group.PartyLayoutType;
import com.tann.dice.gameplay.content.ent.type.HeroCol;
import com.tann.dice.gameplay.content.ent.type.HeroType;
import com.tann.dice.gameplay.content.item.Item;
import com.tann.dice.gameplay.context.DungeonContext;
import com.tann.dice.gameplay.effect.eff.Eff;
import com.tann.dice.gameplay.effect.eff.EffType;
import com.tann.dice.gameplay.effect.eff.keyword.Keyword;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.spell.Spell;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
import com.tann.dice.gameplay.effect.targetable.ability.tactic.Tactic;
import com.tann.dice.gameplay.fightLog.EntSideState;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.modifier.Modifier;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.Choosable;
import com.tann.dice.gameplay.save.SaveState;
import com.tann.dice.gameplay.trigger.personal.Personal;
import com.tann.dice.util.tp.TP;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Headless Gym IPC server over stdin/stdout (NDJSON) for SND-Net.
 * Redirects System.out to System.err after capturing real stdout so libGDX/game logs never corrupt IPC.
 */
public class HeadlessGymServer {

    private static final int MAX_ACTIONS_PER_TURN = 64;
    private static final int MAX_TURNS_PER_BATTLE = 50;
    private static final float HP_PHI_COEF = 0.02f;
    private static final float DENSE_BATTLE_CAP = 0.03f;

    private HeadlessBattleController ctrl;
    private boolean rollingStoppedThisTurn = false;
    private int actionsThisTurn = 0;
    private int currentBattleLevel = -1;

    // Per-battle reward tracking
    private float denseRewardThisBattle = 0f;
    private float remainingKillCap = 0f;
    private float prevPhi = 0f;
    private final Set<Ent> rewardedDeadEnemies = new HashSet<>();
    private final Set<Ent> penalizedDeadHeroes = new HashSet<>();
    private final Map<Ent, Integer> prevHeroHp = new HashMap<>();
    private final Map<Ent, Integer> prevHeroIncoming = new HashMap<>();
    private final Map<Ent, Integer> prevMonsterHp = new HashMap<>();

    private List<HeadlessBattleController.LegalAction> cachedLegalActions = new ArrayList<>();
    private List<HeadlessBattleController.LoadoutSnapshot> pendingLoadouts = new ArrayList<>();
    private final List<PartyLayoutType> pendingPartyLayouts = new ArrayList<>();
    private int pendingDifficulty = 2;

    // 专家评级先验词典与可调低权重系数（可通过环境变量 SND_EXPERT_PRIOR_WEIGHT 调整）
    private final Map<String, Float> expertHeroPriors = new HashMap<>();
    private final Map<String, Float> expertItemPriors = new HashMap<>();
    private final Map<String, Float> expertModPriors = new HashMap<>();
    private final float expertPriorWeight;

    public HeadlessGymServer() {
        float w = 0.4f;
        try {
            String envW = System.getenv("SND_EXPERT_PRIOR_WEIGHT");
            if (envW != null && !envW.isEmpty()) w = Float.parseFloat(envW);
        } catch (Exception ignored) {}
        this.expertPriorWeight = w;
        loadExpertPriors();
    }

    private void loadExpertPriors() {
        try {
            Path p = Paths.get("data", "expert_priors.json");
            if (!Files.exists(p)) return;
            String raw = Files.readString(p, StandardCharsets.UTF_8);
            JsonValue root = new JsonReader().parse(raw);
            loadPriorSection(root.get("heroes"), expertHeroPriors);
            loadPriorSection(root.get("items"), expertItemPriors);
            loadPriorSection(root.get("modifiers"), expertModPriors);
        } catch (Exception e) {
            System.err.println("[HeadlessGymServer] Failed to load expert_priors.json: " + e.getMessage());
        }
    }

    private static void loadPriorSection(JsonValue section, Map<String, Float> target) {
        if (section == null) return;
        for (JsonValue child = section.child; child != null; child = child.next) {
            if (child.name != null) {
                target.put(child.name, child.asFloat());
            }
        }
    }

    private static String stripTags(String s) {
        return s == null ? "" : s.replaceAll("\\[[^\\]]+\\]", "").trim();
    }

    // 进程入口：隔离游戏内部打印日志到 stderr，只保留干净的 NDJSON 通信通道
    public static void main(String[] args) throws Exception {
        PrintStream ipcOut = System.out;
        System.setOut(System.err);

        HeadlessBattleController.initOnce();
        HeadlessGymServer server = new HeadlessGymServer();

        BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(ipcOut, StandardCharsets.UTF_8));

        String line;
        while ((line = reader.readLine()) != null) {
            line = line.trim();
            if (line.isEmpty()) continue;
            String resp = server.handleCommand(line);
            writer.write(resp);
            writer.write('\n');
            writer.flush();
            if (line.contains("\"quit\"")) {
                break;
            }
        }
        HeadlessBattleController.shutdown();
    }

    private String handleCommand(String jsonLine) {
        String cmd = extractString(jsonLine, "cmd", "");
        switch (cmd) {
            case "hello":
                return buildHelloJson();
            case "reset": {
                long seed = extractLong(jsonLine, "seed", System.nanoTime());
                int diff = extractInt(jsonLine, "difficulty", 2);
                reset(seed, diff);
                return buildObsJson();
            }
            case "step":
                return step(jsonLine);
            case "get_loadout_obs":
                return buildLoadoutObsListJson();
            case "select_loadout": {
                int idx = extractInt(jsonLine, "idx", 0);
                if (!pendingLoadouts.isEmpty()) {
                    int safe = Math.max(0, Math.min(idx, pendingLoadouts.size() - 1));
                    ctrl.applyLoadout(pendingLoadouts.get(safe));
                    ctrl.refreshBattleSnapshots();
                    pendingLoadouts.clear();
                    initBattleTracking();
                }
                return buildObsJson();
            }
            case "loadout_summary":
                return "{\"summary\":" + jsonStr(buildPartyLoadoutSummary()) + "}";
            case "trace_labels":
                return buildTraceLabelsJson();
            case "quit":
                return "{\"ok\":true}";
            default:
                return "{\"error\":\"unknown cmd\"}";
        }
    }

    private String buildHelloJson() {
        EffType[] ets = EffType.values();
        StringBuilder eb = new StringBuilder();
        eb.append('[');
        for (int i = 0; i < ets.length; i++) {
            if (i > 0) eb.append(',');
            eb.append(jsonStr(ets[i].name()));
        }
        eb.append(']');
        return "{\"ok\":true"
                + ",\"num_eff_types\":" + ets.length
                + ",\"num_keywords\":" + Keyword.values().length
                + ",\"num_hero_cols\":" + HeroCol.values().length
                + ",\"num_ent_sizes\":" + EntSize.values().length
                + ",\"eff_names\":" + eb
                + "}";
    }

    private void reset(long seed, int difficultyIdx) {
        ctrl = new HeadlessBattleController(seed);
        pendingDifficulty = difficultyIdx;
        pendingLoadouts.clear();
        pendingPartyLayouts.clear();
        // 开局提供 3 个已解锁的队伍模板供 AI 选择：基础 + 2 个随机解锁队伍
        java.util.Random layoutRng = new java.util.Random(seed ^ 0x5DEECE66DL);
        pendingPartyLayouts.add(PartyLayoutType.基础);
        PartyLayoutType[] allLayouts = PartyLayoutType.exceptBasic();
        for (int tries = 0; tries < 32 && pendingPartyLayouts.size() < 3 && allLayouts.length > 0; tries++) {
            PartyLayoutType cand = allLayouts[layoutRng.nextInt(allLayouts.length)];
            if (!pendingPartyLayouts.contains(cand)) {
                pendingPartyLayouts.add(cand);
            }
        }
        currentBattleLevel = 0;
    }

    // 初始化单场战斗的奖励追踪基线（敌方总分上限与血量势能起点）
    private void initBattleTracking() {
        rollingStoppedThisTurn = false;
        actionsThisTurn = 0;
        denseRewardThisBattle = 0f;
        rewardedDeadEnemies.clear();
        penalizedDeadHeroes.clear();
        prevHeroHp.clear();
        prevHeroIncoming.clear();
        prevMonsterHp.clear();
        remainingKillCap = 0f;

        if (ctrl == null || ctrl.isRunEnded()) return;
        Snapshot present = ctrl.getPresent();
        Snapshot future = ctrl.getFuture();
        if (present == null) return;

        currentBattleLevel = ctrl.getContext().getCurrentLevelNumber();
        for (EntState ms : present.getStates(false, null)) {
            if (!ms.isDead() && !ms.isFled()) {
                remainingKillCap += killValue(ms.getEnt().getSize());
                prevMonsterHp.put(ms.getEnt(), ms.getHp());
            }
        }
        for (EntState hs : present.getStates(true, null)) {
            prevHeroHp.put(hs.getEnt(), hs.getHp());
            prevHeroIncoming.put(hs.getEnt(), hs.getIncomingDamage());
        }
        prevPhi = computeHpPhi(present);
    }

    // 执行一步决策并结算奖励、回合推进与战后阶段流转
    private String step(String jsonLine) {
        if (ctrl == null || ctrl.isRunEnded()) {
            return "{\"obs\":" + buildObsJson() + ",\"reward\":0.0,\"done\":true,\"info\":{\"victory\":" + (ctrl != null && ctrl.isRunVictory()) + "}}";
        }

        float reward = -0.0002f; // r_step
        String phase = getCurrentPhaseName();

        if ("PARTY_SELECT".equals(phase)) {
            int actIdx = extractInt(jsonLine, "act_idx", 0);
            int safeIdx = Math.max(0, Math.min(actIdx, pendingPartyLayouts.size() - 1));
            PartyLayoutType chosen = pendingPartyLayouts.get(safeIdx);
            pendingPartyLayouts.clear();
            ctrl.startClassicRun(pendingDifficulty, chosen);
            currentBattleLevel = -1;
            initBattleTracking();
            return "{\"obs\":" + buildObsJson() + ",\"reward\":" + reward + ",\"done\":false,\"info\":{}}";
        }

        if ("ROLLING".equals(phase)) {
            int stop = extractInt(jsonLine, "stop", 0);
            if (stop == 1) {
                rollingStoppedThisTurn = true;
            } else {
                boolean[] lock = extractBoolArray(jsonLine, "lock", 16);
                ctrl.rerollHeroes(lock);
                if (ctrl.getRerollsRemaining() <= 0) {
                    rollingStoppedThisTurn = true;
                }
            }
            return "{\"obs\":" + buildObsJson() + ",\"reward\":" + reward + ",\"done\":false,\"info\":{}}";
        }

        if ("LEVEL_END_HERO".equals(phase) || "LEVEL_END_ITEM".equals(phase)) {
            int actIdx = extractInt(jsonLine, "act_idx", 0);
            ctrl.chooseOptionRaw(actIdx);
            if (!ctrl.hasPendingChoices() && !ctrl.isRunEnded()) {
                // 所有战后事件领取完毕后，生成候选配装方案（方案0为静态优化，其余尝试包里被忽略的词条物品）
                pendingLoadouts = ctrl.generateCandidateLoadouts(6);
                ctrl.finishPendingChoicesIfEmpty();
                initBattleTracking();
            }
            return "{\"obs\":" + buildObsJson() + ",\"reward\":" + reward + ",\"done\":" + ctrl.isRunEnded() + ",\"info\":{\"num_loadouts\":" + pendingLoadouts.size() + "}}";
        }

        // TARGETING phase
        int actIdx = extractInt(jsonLine, "act_idx", -1);
        if (cachedLegalActions.isEmpty()) {
            cachedLegalActions = ctrl.getLegalActions();
        }
        if (actIdx < 0 || actIdx >= cachedLegalActions.size()) {
            actIdx = cachedLegalActions.size() - 1; // fallback END_TURN
        }
        HeadlessBattleController.LegalAction action = cachedLegalActions.get(actIdx);
        actionsThisTurn++;
        if (actionsThisTurn >= MAX_ACTIONS_PER_TURN && action.kind != HeadlessBattleController.LegalAction.Kind.END_TURN) {
            action = cachedLegalActions.get(cachedLegalActions.size() - 1);
        }

        int prevTurn = ctrl.getPresent().getTurn();
        boolean turnEnded = (action.kind == HeadlessBattleController.LegalAction.Kind.END_TURN);
        ctrl.stepAction(action);

        // Compute dense + event + hp potential rewards from state diff
        Snapshot present = ctrl.getPresent();
        Snapshot future = ctrl.getFuture();

        reward += computeStepBattleReward(present, future);

        if (turnEnded && !ctrl.isBattleOver()) {
            rollingStoppedThisTurn = false;
            actionsThisTurn = 0;
            if (present.getTurn() >= MAX_TURNS_PER_BATTLE) {
                // Force battle loss on infinite turn cap
                reward += -0.2f;
                return "{\"obs\":" + buildObsJson() + ",\"reward\":" + reward + ",\"done\":true,\"info\":{\"victory\":false,\"turn_cap\":true}}";
            }
        }

        boolean done = false;
        boolean runVictory = false;
        boolean battleJustEnded = ctrl.isBattleOver();
        int nonPermaDeaths = 0;
        int nonPermaTotal = 0;

        if (battleJustEnded) {
            for (EntState hs : present.getStates(true, null)) {
                boolean isPerma = false;
                for (Personal p : hs.getActivePersonals()) {
                    if (p.stopResurrect()) {
                        isPerma = true;
                        break;
                    }
                }
                if (!isPerma) {
                    nonPermaTotal++;
                    if (hs.isDead()) nonPermaDeaths++;
                }
            }
            if (ctrl.isVictory()) {
                reward += ctrl.getContext().isBossFight() ? 0.15f : 0.05f;
                ctrl.advanceAfterBattle();
                if (ctrl.isRunEnded()) {
                    done = true;
                    runVictory = ctrl.isRunVictory();
                    reward += runVictory ? 1.0f : -0.2f;
                } else if (!ctrl.hasPendingChoices()) {
                    initBattleTracking();
                }
            } else {
                ctrl.advanceAfterBattle();
                done = true;
                runVictory = false;
                reward += -0.2f;
            }
        }

        float nonPermaDeathRate = nonPermaTotal > 0 ? (float) nonPermaDeaths / nonPermaTotal : 0f;
        String info = "{\"victory\":" + runVictory
                + ",\"battle_ended\":" + battleJustEnded
                + ",\"non_perma_death_rate\":" + nonPermaDeathRate
                + ",\"level\":" + ctrl.getContext().getCurrentLevelNumber()
                + "}";

        return "{\"obs\":" + buildObsJson()
                + ",\"reward\":" + reward
                + ",\"done\":" + done
                + ",\"info\":" + info + "}";
    }

    // 计算战斗内单步奖励：封顶稠密操作分 + 防刷分击杀池 + 区分永死的阵亡惩罚 + 血量势能差
    private float computeStepBattleReward(Snapshot present, Snapshot future) {
        if (present == null) return 0f;
        float r = 0f;

        // 1. Dense damage, block, heal (capped per battle)
        float effDmg = 0f;
        float effHeal = 0f;
        float effBlock = 0f;

        for (EntState ms : present.getStates(false, null)) {
            Ent m = ms.getEnt();
            int prev = prevMonsterHp.getOrDefault(m, ms.getHp());
            int curr = Math.max(0, ms.getHp());
            if (curr < prev) {
                effDmg += (prev - curr);
            }
            prevMonsterHp.put(m, curr);

            // Kill / Flee event reward (capped by initial enemy pool)
            if ((ms.isDead() || ms.isFled()) && !rewardedDeadEnemies.contains(m)) {
                rewardedDeadEnemies.add(m);
                float kv = Math.min(remainingKillCap, killValue(m.getSize()));
                remainingKillCap -= kv;
                r += kv;
            }
        }

        for (EntState hs : present.getStates(true, null)) {
            Ent h = hs.getEnt();
            int prevHp = prevHeroHp.getOrDefault(h, hs.getHp());
            int currHp = Math.max(0, hs.getHp());
            if (currHp > prevHp) {
                effHeal += (currHp - prevHp);
            }
            prevHeroHp.put(h, currHp);

            int prevInc = prevHeroIncoming.getOrDefault(h, 0);
            int currInc = hs.getIncomingDamage();
            if (currInc < prevInc && !hs.isDead()) {
                effBlock += (prevInc - currInc);
            }
            prevHeroIncoming.put(h, currInc);

            // Hero death penalty (permadeath vs normal half-HP revive)
            if (hs.isDead() && !penalizedDeadHeroes.contains(h)) {
                penalizedDeadHeroes.add(h);
                boolean isPerma = false;
                for (Personal p : hs.getActivePersonals()) {
                    if (p.stopResurrect()) {
                        isPerma = true;
                        break;
                    }
                }
                r += isPerma ? -0.12f : -0.015f;
            }
        }

        float denseAdd = 0.002f * (effDmg + effBlock + effHeal);
        float allowedDense = Math.max(0f, DENSE_BATTLE_CAP - denseRewardThisBattle);
        float actualDense = Math.min(allowedDense, denseAdd);
        denseRewardThisBattle += actualDense;
        r += actualDense;

        // 2. Within-battle HP potential shaping
        float currPhi = computeHpPhi(present);
        r += (currPhi - prevPhi);
        prevPhi = currPhi;

        return r;
    }

    private float computeHpPhi(Snapshot present) {
        List<EntState> heroes = present.getStates(true, null);
        if (heroes.isEmpty()) return 0f;
        float sum = 0f;
        for (EntState hs : heroes) {
            float maxHp = Math.max(1, hs.getMaxHp());
            sum += Math.max(0f, hs.getHp()) / maxHp;
        }
        return HP_PHI_COEF * (sum / heroes.size());
    }

    private float killValue(EntSize size) {
        if (size == null) return 0.015f;
        switch (size) {
            case small: return 0.005f;
            case reg: return 0.015f;
            case big: return 0.03f;
            case huge: return 0.06f;
            default: return 0.015f;
        }
    }

    private String getCurrentPhaseName() {
        if (!pendingPartyLayouts.isEmpty()) {
            return "PARTY_SELECT";
        }
        if (ctrl.hasPendingChoices()) {
            List<Choosable> opts = ctrl.getPendingChoiceOptions();
            if (!opts.isEmpty() && opts.get(0) instanceof Item) {
                return "LEVEL_END_ITEM";
            }
            return "LEVEL_END_HERO";
        }
        if (!ctrl.isBattleOver() && !rollingStoppedThisTurn && ctrl.getRerollsRemaining() > 0) {
            return "ROLLING";
        }
        return "TARGETING";
    }

    // 方案2（Value Reranking）：为每个候选配装生成开局观测，供 Python 价值头批量打分
    private String buildLoadoutObsListJson() {
        if (pendingLoadouts.isEmpty()) {
            return "{\"obs_list\":[]}";
        }
        StringBuilder sb = new StringBuilder(8192);
        sb.append("{\"obs_list\":[");
        for (int i = 0; i < pendingLoadouts.size(); i++) {
            if (i > 0) sb.append(',');
            ctrl.applyLoadout(pendingLoadouts.get(i));
            ctrl.refreshBattleSnapshots();
            sb.append(buildObsJson());
        }
        // Restore candidate 0 until Python explicitly selects the winner
        ctrl.applyLoadout(pendingLoadouts.get(0));
        ctrl.refreshBattleSnapshots();
        sb.append("]}");
        return sb.toString();
    }

    // 将当前完整场面（全局、英雄、怪物、法术、选项、合法动作）序列化为 JSON 观测
    private String buildObsJson() {
        String phase = getCurrentPhaseName();
        DungeonContext ctx = ctrl.getContext();
        Snapshot present = ctrl.getPresent();
        Snapshot future = ctrl.getFuture();

        StringBuilder sb = new StringBuilder(4096);
        sb.append("{\"phase\":\"").append(phase).append('"');
        sb.append(",\"level\":").append(ctx != null ? ctx.getCurrentLevelNumber() : 0);
        sb.append(",\"total_levels\":").append(ctx != null ? ctx.getTotalLength() : 20);
        sb.append(",\"is_boss\":").append(ctx != null && ctx.isBossFight() ? 1 : 0);
        sb.append(",\"turn\":").append(present != null ? present.getTurn() : 0);
        sb.append(",\"rerolls\":").append(ctx != null ? ctrl.getRerollsRemaining() : 0);
        sb.append(",\"mana\":").append(present != null ? present.getTotalMana() : 0);
        sb.append(",\"max_mana\":").append(present != null ? present.getMaxMana() : 0);

        // Modifiers (empty in Stage 1 Normal mode)
        sb.append(",\"modifiers\":[");
        if (ctx != null) {
            List<Modifier> mods = ctrl.getActiveModifiers();
            for (int i = 0; i < mods.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(Math.floorMod(mods.get(i).getName().hashCode(), 512));
            }
        }
        sb.append(']');

        // Heroes
        List<Ent> heroEnts = new ArrayList<>();
        sb.append(",\"heroes\":[");
        if (present != null) {
            List<EntState> hStates = present.getStates(true, null);
            for (int i = 0; i < hStates.size(); i++) {
                if (i > 0) sb.append(',');
                EntState hs = hStates.get(i);
                Hero h = (Hero) hs.getEnt();
                heroEnts.add(h);
                EntState fhs = future != null ? future.getState(h) : null;
                appendHeroJson(sb, h, hs, fhs);
            }
        }
        sb.append(']');

        // Monsters
        List<Ent> monsterEnts = new ArrayList<>();
        sb.append(",\"monsters\":[");
        if (present != null) {
            List<EntState> mStates = present.getStates(false, null);
            for (int i = 0; i < mStates.size(); i++) {
                if (i > 0) sb.append(',');
                EntState ms = mStates.get(i);
                monsterEnts.add(ms.getEnt());
                appendMonsterJson(sb, ms, present, heroEnts);
            }
        }
        sb.append(']');

        // Abilities (Spells + Tactics: exported in BOTH ROLLING and TARGETING so rolling knows Tactic targets)
        List<Ability> abilityList = new ArrayList<>();
        sb.append(",\"abilities\":[");
        if (present != null && ("ROLLING".equals(phase) || "TARGETING".equals(phase))) {
            List<TP<Ability, Boolean>> abilities = SpellUtils.getAvailableSpells(present);
            int aIdx = 0;
            for (TP<Ability, Boolean> tp : abilities) {
                Ability ab = tp.a;
                if (!present.isAbilityAvailable(ab)) continue;
                boolean isTactic = ab instanceof Tactic;
                boolean canCast = ab.isUsable(present);
                int tacticCost = isTactic ? ((Tactic) ab).getNumCost() : 0;
                if (ab instanceof Spell) {
                    Spell sp = (Spell) ab;
                    canCast = canCast && sp.canCast(present) && present.getTotalMana() >= present.getAbilityCost(sp);
                }
                if (aIdx > 0) sb.append(',');
                aIdx++;
                abilityList.add(ab);
                Eff eff = ab.getDerivedEffects(present);
                sb.append("{\"cost\":").append(isTactic ? 0 : present.getAbilityCost(ab));
                sb.append(",\"can_cast\":").append(canCast ? 1 : 0);
                sb.append(",\"is_tactic\":").append(isTactic ? 1 : 0);
                sb.append(",\"cost_heroes\":[");
                if (isTactic && canCast) {
                    List<Integer> usedIdx = ((Tactic) ab).getUsedHeroIndices(present);
                    if (usedIdx != null) {
                        for (int ci = 0; ci < usedIdx.size(); ci++) {
                            if (ci > 0) sb.append(',');
                            sb.append(usedIdx.get(ci));
                        }
                    }
                }
                sb.append(']');
                sb.append(",\"eff\":");
                appendEffJson(sb, eff);
                sb.append('}');
            }
        }
        sb.append(']');

        // Options (party select, post-battle rewards, upgrades, modifiers & rare events)
        sb.append(",\"options\":[");
        if ("PARTY_SELECT".equals(phase)) {
            for (int i = 0; i < pendingPartyLayouts.size(); i++) {
                if (i > 0) sb.append(',');
                PartyLayoutType pl = pendingPartyLayouts.get(i);
                HeroCol[] cols = pl.getColsInstance();
                int primaryCol = (cols != null && cols.length > 0 && cols[0] != null) ? cols[0].ordinal() : -1;
                sb.append("{\"type\":4")
                        .append(",\"tier\":").append(pl.ordinal())
                        .append(",\"col\":").append(primaryCol)
                        .append(",\"hero_idx\":-1")
                        .append(",\"slot_idx\":1")
                        .append(",\"prior\":0.0")
                        .append('}');
            }
        } else if ("LEVEL_END_HERO".equals(phase) || "LEVEL_END_ITEM".equals(phase)) {
            List<Choosable> opts = ctrl.getPendingChoiceOptions();
            for (int i = 0; i < opts.size(); i++) {
                if (i > 0) sb.append(',');
                Choosable c = opts.get(i);
                int optType = (c instanceof HeroType) ? 0 : (c instanceof Item) ? 1 : (c instanceof Modifier) ? 2 : 3;
                int tier = c.getTier();
                int col = -1;
                float bestDelta = 0f;
                String cleanName = stripTags(c.getName());
                if (c instanceof HeroType) {
                    HeroType ht = (HeroType) c;
                    col = ht.heroCol.ordinal();
                    bestDelta = expertPriorWeight * expertHeroPriors.getOrDefault(cleanName, 0f);
                } else if (c instanceof Item) {
                    Item it = (Item) c;
                    for (Hero h : ctrl.getContext().getParty().getHeroes()) {
                        float d = ctrl.evaluateItemEquipDelta(h, it);
                        if (d > bestDelta) bestDelta = d;
                    }
                    float expPrior = expertItemPriors.getOrDefault(cleanName, 0f);
                    bestDelta = 0.35f * bestDelta + expertPriorWeight * expPrior;
                } else if (c instanceof Modifier) {
                    bestDelta = expertPriorWeight * expertModPriors.getOrDefault(cleanName, 0f);
                } else {
                    // General Choosable (0-tier tweak, right-side keyword, -1/4 tier random item, etc.)
                    bestDelta = expertPriorWeight * (c.isPositive() ? 0.15f * Math.max(0, tier) : -0.3f);
                }
                sb.append("{\"type\":").append(optType)
                        .append(",\"tier\":").append(tier)
                        .append(",\"col\":").append(col)
                        .append(",\"hero_idx\":-1")
                        .append(",\"slot_idx\":").append(c.isPositive() ? 1 : 0)
                        .append(",\"prior\":").append(bestDelta)
                        .append('}');
            }
        }
        sb.append(']');

        // Legal actions
        cachedLegalActions.clear();
        sb.append(",\"actions\":[");
        if ("TARGETING".equals(phase)) {
            cachedLegalActions = ctrl.getLegalActions();
            for (int i = 0; i < cachedLegalActions.size(); i++) {
                if (i > 0) sb.append(',');
                HeadlessBattleController.LegalAction la = cachedLegalActions.get(i);
                int kind = la.kind.ordinal();
                int srcType = 0;
                int srcIdx = 0;
                if (la.kind == HeadlessBattleController.LegalAction.Kind.USE_DIE) {
                    srcType = 1;
                    srcIdx = heroEnts.indexOf(la.targetable.getSource());
                } else if (la.kind == HeadlessBattleController.LegalAction.Kind.CAST_ABILITY) {
                    srcType = 2;
                    srcIdx = abilityList.indexOf((Ability) la.targetable);
                }
                int tgtType = 0;
                int tgtIdx = -1;
                if (la.target != null) {
                    int hIdx = heroEnts.indexOf(la.target);
                    if (hIdx >= 0) {
                        tgtType = 1;
                        tgtIdx = hIdx;
                    } else {
                        int mIdx = monsterEnts.indexOf(la.target);
                        if (mIdx >= 0) {
                            tgtType = 2;
                            tgtIdx = mIdx;
                        }
                    }
                }
                sb.append("{\"kind\":").append(kind)
                        .append(",\"src_type\":").append(srcType)
                        .append(",\"src_idx\":").append(Math.max(0, srcIdx))
                        .append(",\"tgt_type\":").append(tgtType)
                        .append(",\"tgt_idx\":").append(tgtIdx)
                        .append('}');
            }
        } else if ("PARTY_SELECT".equals(phase)) {
            for (int i = 0; i < pendingPartyLayouts.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append("{\"kind\":4,\"src_type\":3,\"src_idx\":").append(i).append(",\"tgt_type\":0,\"tgt_idx\":-1}");
            }
        } else if ("LEVEL_END_HERO".equals(phase) || "LEVEL_END_ITEM".equals(phase)) {
            int nOpts = ctrl.getPendingChoiceOptions().size();
            for (int i = 0; i < nOpts; i++) {
                if (i > 0) sb.append(',');
                sb.append("{\"kind\":3,\"src_type\":3,\"src_idx\":").append(i).append(",\"tgt_type\":0,\"tgt_idx\":-1}");
            }
        }
        sb.append(']');

        sb.append('}');
        return sb.toString();
    }

    private void appendHeroJson(StringBuilder sb, Hero h, EntState hs, EntState fhs) {
        sb.append("{\"hp\":").append(hs.getHp());
        sb.append(",\"max_hp\":").append(hs.getMaxHp());
        sb.append(",\"shields\":").append(hs.getShields());
        sb.append(",\"poison\":").append(hs.getPoisonDamageTaken());
        sb.append(",\"incoming\":").append(hs.getIncomingDamage());
        sb.append(",\"future_hp\":").append(fhs != null ? fhs.getHp() : hs.getHp());
        sb.append(",\"future_dead\":").append(fhs != null && fhs.isDead() ? 1 : 0);
        sb.append(",\"in_buffs\":").append(fhs != null && fhs.hasIncomingBuffs() ? 1 : 0);
        sb.append(",\"buffs\":").append(hs.numBuffs());
        sb.append(",\"col\":").append(h.getHeroType().heroCol.ordinal());
        sb.append(",\"size\":").append(h.getSize().ordinal());
        sb.append(",\"tier\":").append(h.getHeroType().getTier());
        sb.append(",\"dead\":").append(hs.isDead() ? 1 : 0);
        sb.append(",\"used\":").append(ctrl.isHeroUsedThisTurn(h) ? 1 : 0);
        sb.append(",\"locked\":").append(h.getDie().getState() == Die.DieState.Locked ? 1 : 0);
        int upIdx = h.getDie().getSideIndex();
        sb.append(",\"up_idx\":").append(upIdx);

        // 6 sides
        List<EntSideState> sides = hs.getAllSideStates();
        String upDesc = (upIdx >= 0 && upIdx < sides.size()) ? sides.get(upIdx).describe() : "";
        sb.append(",\"up_desc\":").append(jsonStr(upDesc));
        sb.append(",\"sides\":[");
        for (int i = 0; i < sides.size(); i++) {
            if (i > 0) sb.append(',');
            appendEffJson(sb, sides.get(i).getCalculatedEffect());
        }
        sb.append(']');

        // Personals / traits
        sb.append(",\"traits\":[");
        List<Personal> personals = hs.getActivePersonals();
        for (int i = 0; i < personals.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(Math.floorMod(personals.get(i).getClass().getSimpleName().hashCode(), 512));
        }
        sb.append(']');
        sb.append('}');
    }

    private void appendMonsterJson(StringBuilder sb, EntState ms, Snapshot present, List<Ent> heroEnts) {
        Ent m = ms.getEnt();
        sb.append("{\"hp\":").append(ms.getHp());
        sb.append(",\"max_hp\":").append(ms.getMaxHp());
        sb.append(",\"shields\":").append(ms.getShields());
        sb.append(",\"poison\":").append(ms.getPoisonDamageTaken());
        sb.append(",\"size\":").append(m.getSize().ordinal());
        sb.append(",\"dead\":").append((ms.isDead() || ms.isFled()) ? 1 : 0);
        sb.append(",\"imm_phys\":").append(ms.immuneToDamage(false) ? 1 : 0);
        sb.append(",\"imm_spell\":").append(ms.immuneToDamage(true) ? 1 : 0);
        sb.append(",\"trig_pip\":").append(ms.getMinTriggerPipHp());

        // Current die side
        int upIdx = m.getDie().getSideIndex();
        List<EntSideState> sides = ms.getAllSideStates();
        Eff upEff = (upIdx >= 0 && upIdx < sides.size()) ? sides.get(upIdx).getCalculatedEffect() : null;
        sb.append(",\"up_eff\":");
        appendEffJson(sb, upEff);
        String upDesc = (upIdx >= 0 && upIdx < sides.size()) ? sides.get(upIdx).describe() : "";
        sb.append(",\"up_desc\":").append(jsonStr(upDesc));

        // Find target hero index from Snapshot.getAllTargeters
        int tgtHeroIdx = -1;
        for (int i = 0; i < heroEnts.size(); i++) {
            List<Ent> targeters = present.getAllTargeters(heroEnts.get(i), true);
            if (targeters != null && targeters.contains(m)) {
                tgtHeroIdx = i;
                break;
            }
        }
        sb.append(",\"tgt_hero\":").append(tgtHeroIdx);

        // Personals / traits
        sb.append(",\"traits\":[");
        List<Personal> personals = ms.getActivePersonals();
        for (int i = 0; i < personals.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(Math.floorMod(personals.get(i).getClass().getSimpleName().hashCode(), 512));
        }
        sb.append(']');
        sb.append('}');
    }

    private void appendEffJson(StringBuilder sb, Eff eff) {
        if (eff == null) {
            sb.append("{\"t\":0,\"v\":0,\"kw\":[]}");
            return;
        }
        EffType et = eff.getType();
        int val = (et == EffType.空白 || eff.getValue() == -999) ? 0 : eff.getValue();
        sb.append("{\"t\":").append(et.ordinal());
        sb.append(",\"v\":").append(val);
        sb.append(",\"kw\":[");
        List<Keyword> kws = eff.getKeywords();
        for (int i = 0; i < kws.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(kws.get(i).ordinal());
        }
        sb.append("]}");
    }

    private String buildPartyLoadoutSummary() {
        if (ctrl == null || ctrl.getContext() == null || ctrl.getContext().getParty() == null) return "";
        StringBuilder sb = new StringBuilder();
        for (Hero h : ctrl.getContext().getParty().getHeroes()) {
            List<Item> its = h.getItems();
            if (its == null || its.isEmpty()) continue;
            if (sb.length() > 0) sb.append(", ");
            sb.append(stripTags(h.getName(true))).append(":[");
            for (int i = 0; i < its.size(); i++) {
                if (i > 0) sb.append('+');
                sb.append(stripTags(its.get(i).getName()));
            }
            sb.append(']');
        }
        return sb.toString();
    }

    // 导出人类可读的实体名称、骰面效果描述、动作文本以及原版游戏 SaveState 粘贴码
    private String buildTraceLabelsJson() {
        String phase = getCurrentPhaseName();
        Snapshot present = ctrl.getPresent();
        StringBuilder sb = new StringBuilder(4096);

        sb.append("{\"phase\":").append(jsonStr(phase));

        // 1. 英雄名称与当前朝上骰面效果
        sb.append(",\"hero_names\":[");
        sb.append("");
        List<String> heroSides = new ArrayList<>();
        if (present != null) {
            List<EntState> hsList = present.getStates(true, null);
            for (int i = 0; i < hsList.size(); i++) {
                if (i > 0) sb.append(',');
                EntState hs = hsList.get(i);
                Hero h = (Hero) hs.getEnt();
                sb.append(jsonStr(h.getName(true)));
                int upIdx = h.getDie().getSideIndex();
                List<EntSideState> sides = hs.getAllSideStates();
                String desc = (upIdx >= 0 && upIdx < sides.size())
                        ? sides.get(upIdx).describe()
                        : "未知";
                heroSides.add(desc);
            }
        }
        sb.append("],\"hero_up_descs\":[");
        for (int i = 0; i < heroSides.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(heroSides.get(i)));
        }

        // 2. 怪物名称与当前意图
        sb.append("],\"monster_names\":[");
        List<String> monIntents = new ArrayList<>();
        if (present != null) {
            List<EntState> msList = present.getStates(false, null);
            for (int i = 0; i < msList.size(); i++) {
                if (i > 0) sb.append(',');
                EntState ms = msList.get(i);
                Ent m = ms.getEnt();
                sb.append(jsonStr(m.getName(true)));
                int upIdx = m.getDie().getSideIndex();
                List<EntSideState> sides = ms.getAllSideStates();
                String desc = (upIdx >= 0 && upIdx < sides.size())
                        ? sides.get(upIdx).describe()
                        : "未知";
                monIntents.add(desc);
            }
        }
        sb.append("],\"monster_intents\":[");
        for (int i = 0; i < monIntents.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(monIntents.get(i)));
        }

        // 3. 合法动作、队伍选择或战后选项文本
        sb.append("],\"action_descs\":[");
        if ("PARTY_SELECT".equals(phase)) {
            for (int i = 0; i < pendingPartyLayouts.size(); i++) {
                if (i > 0) sb.append(',');
                PartyLayoutType pl = pendingPartyLayouts.get(i);
                HeroCol[] cols = pl.getColsInstance();
                StringBuilder cs = new StringBuilder();
                if (cols != null) {
                    for (int j = 0; j < cols.length; j++) {
                        if (j > 0) cs.append('/');
                        cs.append(cols[j] != null ? cols[j].name() : "随机");
                    }
                }
                sb.append(jsonStr("队伍: " + pl.name() + " [" + cs + "]"));
            }
        } else if ("TARGETING".equals(phase)) {
            if (cachedLegalActions.isEmpty()) {
                cachedLegalActions = ctrl.getLegalActions();
            }
            for (int i = 0; i < cachedLegalActions.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(jsonStr(cachedLegalActions.get(i).toString()));
            }
        } else if ("PARTY_SELECT".equals(phase)) {
            for (int i = 0; i < pendingPartyLayouts.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append("{\"kind\":4,\"src_type\":3,\"src_idx\":").append(i).append(",\"tgt_type\":0,\"tgt_idx\":-1}");
            }
        } else if ("LEVEL_END_HERO".equals(phase) || "LEVEL_END_ITEM".equals(phase)) {
            List<Choosable> opts = ctrl.getPendingChoiceOptions();
            for (int i = 0; i < opts.size(); i++) {
                if (i > 0) sb.append(',');
                Choosable c = opts.get(i);
                sb.append(jsonStr(c.getName() + " (T" + c.getTier() + ") - " + c.describe()));
            }
        }
        sb.append(']');

        // 3.5 可用技能名称（法术/战术标题，与 abilities 顺序一致）
        sb.append(",\"ability_names\":[");
        if (present != null && ("ROLLING".equals(phase) || "TARGETING".equals(phase))) {
            List<TP<Ability, Boolean>> abilities = SpellUtils.getAvailableSpells(present);
            int aIdx = 0;
            for (TP<Ability, Boolean> tp : abilities) {
                Ability ab = tp.a;
                if (!present.isAbilityAvailable(ab)) continue;
                if (aIdx > 0) sb.append(',');
                aIdx++;
                String tag = (ab instanceof Tactic) ? "[战术]" : "[法术]";
                sb.append(jsonStr(tag + ab.getTitle()));
            }
        }
        sb.append(']');

        // 4. 原版游戏 SaveState 粘贴导入码（可用于在游戏内 Paste 复现或接管该场面）
        String pasteStr = "";
        try {
            if (ctrl.getContext() != null && ctrl.getFightLog() != null && !ctrl.hasPendingChoices()) {
                SaveState ss = new SaveState(
                        ctrl.getContext(),
                        ctrl.getFightLog().serialiseCommands(),
                        ctrl.getFightLog().serialiseSides(),
                        new ArrayList<>()
                );
                pasteStr = ss.getSaveString();
            }
        } catch (Exception ignored) {
            pasteStr = "";
        }
        sb.append(",\"paste_str\":").append(jsonStr(pasteStr));
        sb.append('}');
        return sb.toString();
    }

    private static String jsonStr(String s) {
        if (s == null) return "\"\"";
        StringBuilder out = new StringBuilder(s.length() + 4);
        out.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\n': out.append("\\n"); break;
                case '\r': out.append("\\r"); break;
                case '\t': out.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        out.append(String.format("\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
            }
        }
        out.append('"');
        return out.toString();
    }

    // --- Minimal zero-dependency JSON field extractors ---
    private static String extractString(String json, String key, String def) {
        String pat = "\"" + key + "\":\"";
        int idx = json.indexOf(pat);
        if (idx < 0) return def;
        int start = idx + pat.length();
        int end = json.indexOf('"', start);
        return end > start ? json.substring(start, end) : def;
    }

    private static int extractInt(String json, String key, int def) {
        String pat = "\"" + key + "\":";
        int idx = json.indexOf(pat);
        if (idx < 0) return def;
        int start = idx + pat.length();
        int end = start;
        while (end < json.length() && (Character.isDigit(json.charAt(end)) || json.charAt(end) == '-')) end++;
        try {
            return Integer.parseInt(json.substring(start, end));
        } catch (Exception e) {
            return def;
        }
    }

    private static long extractLong(String json, String key, long def) {
        String pat = "\"" + key + "\":";
        int idx = json.indexOf(pat);
        if (idx < 0) return def;
        int start = idx + pat.length();
        int end = start;
        while (end < json.length() && (Character.isDigit(json.charAt(end)) || json.charAt(end) == '-')) end++;
        try {
            return Long.parseLong(json.substring(start, end));
        } catch (Exception e) {
            return def;
        }
    }

    private static boolean[] extractBoolArray(String json, String key, int maxLen) {
        boolean[] res = new boolean[maxLen];
        String pat = "\"" + key + "\":[";
        int idx = json.indexOf(pat);
        if (idx < 0) return res;
        int start = idx + pat.length();
        int end = json.indexOf(']', start);
        if (end < 0) return res;
        String[] parts = json.substring(start, end).split(",");
        for (int i = 0; i < Math.min(parts.length, maxLen); i++) {
            String p = parts[i].trim();
            res[i] = "1".equals(p) || "true".equalsIgnoreCase(p);
        }
        return res;
    }
}
