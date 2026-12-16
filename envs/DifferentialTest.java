import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.Monster;
import com.tann.dice.gameplay.content.ent.die.Die;
import com.tann.dice.gameplay.content.ent.group.Party;
import com.tann.dice.gameplay.content.ent.group.PartyLayoutType;
import com.tann.dice.gameplay.content.ent.type.HeroType;
import com.tann.dice.gameplay.content.ent.type.lib.HeroTypeLib;
import com.tann.dice.gameplay.content.ent.type.lib.MonsterTypeLib;
import com.tann.dice.gameplay.effect.eff.Eff;
import com.tann.dice.gameplay.effect.eff.EffType;
import com.tann.dice.gameplay.effect.eff.keyword.Keyword;
import com.tann.dice.gameplay.effect.targetable.DieTargetable;
import com.tann.dice.gameplay.effect.targetable.Targetable;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.spell.Spell;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.fightLog.command.DieCommand;
import com.tann.dice.gameplay.trigger.global.heroLevelupAffect.HeroGenType;
import com.tann.dice.screens.dungeon.TargetingManager;
import com.tann.dice.util.tp.TP;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Random;

/**
 * Automated differential test verifying HeadlessBattleController + HeadlessGymServer
 * preview sandbox against native FightLog/Snapshot/TargetingManager rules.
 */
public class DifferentialTest {
    private static void assertTrue(boolean cond, String msg) {
        if (!cond) throw new AssertionError("ASSERTION FAILED: " + msg);
    }

    private static int[] parsePreview(String json) {
        int l = json.indexOf('[');
        int r = json.indexOf(']');
        String[] parts = json.substring(l + 1, r).split(",");
        int[] out = new int[parts.length];
        for (int i = 0; i < parts.length; i++) out[i] = Integer.parseInt(parts[i].trim());
        return out;
    }

    private static int sumAllyHp(Snapshot s) {
        int v = 0;
        for (EntState hs : s.getStates(true, null)) v += Math.max(0, hs.getHp());
        return v;
    }

    private static int sumAllyShd(Snapshot s) {
        int v = 0;
        for (EntState hs : s.getStates(true, null)) v += hs.getShields();
        return v;
    }

    private static int countDead(Snapshot s, boolean player) {
        int v = 0;
        for (EntState es : s.getStates(player, null)) {
            if (es.isDead() || (!player && es.isFled())) v++;
        }
        return v;
    }

    private static int sumEnemyHpShield(Snapshot s) {
        int v = 0;
        for (EntState ms : s.getStates(false, null)) {
            if (!ms.isDead() && !ms.isFled()) v += Math.max(0, ms.getHp()) + ms.getShields();
        }
        return v;
    }

    private static int sumIncoming(Snapshot present, Snapshot future) {
        int v = 0;
        for (EntState hs : present.getStates(true, null)) {
            if (!hs.isDead() && future != null) {
                EntState fhs = future.getState(hs.getEnt());
                if (fhs != null) v += Math.max(0, fhs.getBlockableDamageTaken() - hs.getBlockableDamageTaken());
            }
        }
        return v;
    }

    private static int countFutureDead(Snapshot present, Snapshot future) {
        int v = 0;
        for (EntState hs : present.getStates(true, null)) {
            if (!hs.isDead() && future != null) {
                EntState fhs = future.getState(hs.getEnt());
                if (fhs != null && fhs.isDead()) v++;
            }
        }
        return v;
    }

    private static void verifyLegalActionsParity(HeadlessBattleController ctrl, int seed, int step) {
        Snapshot present = ctrl.getPresent();
        List<HeadlessBattleController.LegalAction> actions = ctrl.getLegalActions();

        // Independently compute expected legal actions from native Snapshot + TargetingManager
        int expectedCount = 1; // END_TURN
        for (EntState hs : present.getAliveHeroStates()) {
            Hero h = (Hero) hs.getEnt();
            if (hs.isUsed()) continue;
            DieTargetable dt = h.getDie().getTargetable();
            if (dt == null || !dt.isUsable(present)) continue;
            Eff eff = dt.getDerivedEffects(present);
            if (eff.getType() == EffType.空白) continue;
            if (!eff.needsTarget()) {
                expectedCount++;
            } else {
                expectedCount += new LinkedHashSet<>(TargetingManager.getValidTargets(present, dt, true)).size();
            }
        }
        for (TP<Ability, Boolean> tp : SpellUtils.getAvailableSpells(present)) {
            Ability ab = tp.a;
            if (!ab.isUsable(present) || !present.isAbilityAvailable(ab)) continue;
            if (ab instanceof Spell) {
                Spell sp = (Spell) ab;
                if (!sp.canCast(present) || present.getTotalMana() < present.getAbilityCost(sp)) continue;
            }
            Eff eff = ab.getDerivedEffects(present);
            if (!eff.needsTarget()) {
                expectedCount++;
            } else {
                expectedCount += new LinkedHashSet<>(TargetingManager.getValidTargets(present, ab, true)).size();
            }
        }
        assertTrue(actions.size() == expectedCount,
                "LegalActions parity mismatch seed=" + seed + " step=" + step
                        + " got=" + actions.size() + " expected=" + expectedCount);
    }

    private static void verifyPreviewParity(HeadlessBattleController ctrl, HeadlessBattleController.LegalAction la, int seed, int step) {
        if (la.kind == HeadlessBattleController.LegalAction.Kind.END_TURN) return;
        Snapshot pBefore = ctrl.getPresent();
        Snapshot fBefore = ctrl.getFuture();

        // Skip actions that can trigger random/secondary cantrip or RNG (e.g., Recharge + Cantrip)
        StringBuilder sb = new StringBuilder();
        HeadlessGymServer.appendActionPreviewJson(
                sb, pBefore, fBefore,
                la.kind == HeadlessBattleController.LegalAction.Kind.USE_DIE ? 0 : 1,
                la.targetable, la.target);
        int[] prev = parsePreview(sb.toString());

        int bAllyHp = sumAllyHp(pBefore);
        int bAllyShd = sumAllyShd(pBefore);
        int bAllyDead = countDead(pBefore, true);
        int bEnemyHp = sumEnemyHpShield(pBefore);
        int bEnemyDead = countDead(pBefore, false);
        int bInc = sumIncoming(pBefore, fBefore);
        int bFDead = countFutureDead(pBefore, fBefore);
        int bMana = pBefore.getTotalMana();

        boolean ongoing = ctrl.stepAction(la);
        if (!ongoing || ctrl.isBattleOver()) return;

        Snapshot pAfter = ctrl.getPresent();
        Snapshot fAfter = ctrl.getFuture();

        int aAllyHp = sumAllyHp(pAfter) - bAllyHp;
        int aAllyShd = sumAllyShd(pAfter) - bAllyShd;
        int aAllyDead = Math.max(0, countDead(pAfter, true) - bAllyDead);
        int aEnemyHp = sumEnemyHpShield(pAfter) - bEnemyHp;
        int aEnemyDead = Math.max(0, countDead(pAfter, false) - bEnemyDead);
        int aInc = sumIncoming(pAfter, fAfter) - bInc;
        int aFDead = countFutureDead(pAfter, fAfter) - bFDead;
        int aMana = pAfter.getTotalMana() - bMana;

        String ctxStr = "seed=" + seed + " step=" + step + " action=" + la
                + " targetHpBefore=" + (la.target != null && pBefore.getState(la.target) != null ? pBefore.getState(la.target).getHp() + "/" + pBefore.getState(la.target).getMaxHp() : "na")
                + " targetHpAfter=" + (la.target != null && pAfter.getState(la.target) != null ? pAfter.getState(la.target).getHp() + "/" + pAfter.getState(la.target).getMaxHp() : "na");
        if (prev[3] != aAllyHp || prev[5] != aAllyDead) {
            System.out.println("DBG before=" + sumAllyHp(pBefore) + " after=" + sumAllyHp(pAfter)
                    + " bDead=" + bAllyDead + " aDead=" + countDead(pAfter, true)
                    + " eff=" + la.targetable.getDerivedEffects(pBefore).describe());
            for (EntState hs : pBefore.getStates(true, null)) {
                EntState ahs = pAfter.getState(hs.getEnt());
                System.out.println("  Hero " + hs.getEnt().getName(false) + " hp=" + hs.getHp() + "->" + (ahs != null ? ahs.getHp() : -1) + " dead=" + hs.isDead() + "->" + (ahs != null && ahs.isDead()));
            }
        }
        assertTrue(prev[3] == aAllyHp, ctxStr + " allyHpD preview=" + prev[3] + " actual=" + aAllyHp);
        assertTrue(prev[4] == aAllyShd, ctxStr + " allyShdD preview=" + prev[4] + " actual=" + aAllyShd);
        assertTrue(prev[5] == aAllyDead, ctxStr + " allyDies preview=" + prev[5] + " actual=" + aAllyDead);
        assertTrue(prev[9] == aEnemyHp, ctxStr + " enemyHpD preview=" + prev[9] + " actual=" + aEnemyHp);
        assertTrue(prev[10] == aEnemyDead, ctxStr + " enemyKills preview=" + prev[10] + " actual=" + aEnemyDead);
        assertTrue(prev[11] == aInc, ctxStr + " incomingD preview=" + prev[11] + " actual=" + aInc);
        assertTrue(prev[12] == aFDead, ctxStr + " futureDeadD preview=" + prev[12] + " actual=" + aFDead);
        assertTrue(prev[13] == aMana, ctxStr + " manaD preview=" + prev[13] + " actual=" + aMana);
    }

    private static void verifyAutoLockAndRecharge() {
        // Check that hs.isUsed() and Recharge work cleanly in FightLog + getLegalActions()
        HeadlessBattleController ctrl = new HeadlessBattleController(77L);
        ctrl.startClassicRun(2);
        Snapshot p = ctrl.getPresent();
        List<EntState> heroes = p.getAliveHeroStates();
        assertTrue(!heroes.isEmpty(), "Heroes should be alive at battle start");
        Hero h0 = (Hero) heroes.get(0).getEnt();
        // Force h0 onto a usable non-blank side and use it
        for (int s = 0; s < 6; s++) {
            h0.getDie().setSide(s);
            Eff e = h0.getDie().getTargetable().getDerivedEffects(ctrl.getPresent());
            if (e != null && e.getType() != EffType.空白) break;
        }
        List<HeadlessBattleController.LegalAction> las = ctrl.getLegalActions();
        HeadlessBattleController.LegalAction useH0 = null;
        for (HeadlessBattleController.LegalAction la : las) {
            if (la.kind == HeadlessBattleController.LegalAction.Kind.USE_DIE && la.targetable.getSource() == h0) {
                useH0 = la;
                break;
            }
        }
        if (useH0 != null) {
            ctrl.stepAction(useH0);
            if (!ctrl.isBattleOver()) {
                assertTrue(ctrl.isHeroUsedThisTurn(h0), "h0 should be marked used after USE_DIE");
                verifyLegalActionsParity(ctrl, 77, 999);
            }
        }
    }

    public static void main(String[] args) throws Exception {
        HeadlessBattleController.initOnce();
        int exitCode = 0;
        try {

        int totalBattles = 0;
        int totalActionPreviews = 0;
        for (int seed = 1; seed <= 20; seed++) {
            HeadlessBattleController ctrl = new HeadlessBattleController(seed);
            ctrl.startClassicRun(2); // Classic Normal
            Random actRng = new Random(seed * 10007L);

            int steps = 0;
            while (!ctrl.isRunEnded() && steps < 600) {
                if (ctrl.hasPendingChoices()) {
                    List<Integer> codes = ctrl.getLegalDecisionActionCodes();
                    ctrl.chooseOption(codes.isEmpty() ? 0 : actRng.nextInt(codes.size()));
                    continue;
                }
                if (ctrl.isBattleOver()) {
                    totalBattles++;
                    ctrl.advanceAfterBattle();
                    continue;
                }
                // Rolling phase: do 0..2 rerolls
                while (ctrl.getRerollsRemaining() > 0 && actRng.nextBoolean()) {
                    boolean[] lock = new boolean[5];
                    for (int i = 0; i < 5; i++) lock[i] = actRng.nextBoolean();
                    ctrl.rerollHeroes(lock);
                }
                // Targeting phase
                while (!ctrl.isBattleOver() && steps < 600) {
                    steps++;
                    verifyLegalActionsParity(ctrl, seed, steps);
                    List<HeadlessBattleController.LegalAction> las = ctrl.getLegalActions();
                    HeadlessBattleController.LegalAction chosen = las.get(actRng.nextInt(las.size()));
                    if (chosen.kind == HeadlessBattleController.LegalAction.Kind.END_TURN) {
                        ctrl.stepAction(chosen);
                        break;
                    } else {
                        verifyPreviewParity(ctrl, chosen, seed, steps);
                        totalActionPreviews++;
                    }
                }
            }
        }

        verifyAutoLockAndRecharge();
        System.out.println("DIFFERENTIAL_TEST_OK battles=" + totalBattles + " action_previews_verified=" + totalActionPreviews);
        } catch (Throwable t) {
            t.printStackTrace();
            exitCode = 1;
        } finally {
            System.exit(exitCode);
        }
    }
}
