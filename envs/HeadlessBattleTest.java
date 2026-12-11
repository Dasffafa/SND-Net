import com.tann.dice.gameplay.content.ent.group.PartyLayoutType;
import com.tann.dice.gameplay.effect.eff.EffType;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.progress.stats.stat.Stat;
import java.util.List;
import java.util.Random;

public class HeadlessBattleTest {
    public static void main(String[] args) throws Exception {
        HeadlessBattleController.initOnce();
        try {
            // 1. Detailed single-battle trace
            HeadlessBattleController ctrl = new HeadlessBattleController(42L);
            ctrl.startClassicRun(1); // Classic Normal

            Random rng = new Random(42L);
            int maxTurns = 30;
            System.out.println("=== DETAILED BATTLE TRACE ===");
            for (int turn = 1; turn <= maxTurns && !ctrl.isBattleOver(); turn++) {
                Snapshot p = ctrl.getPresent();
                Snapshot f = ctrl.getFuture();
                System.out.println("\n[Turn " + turn + "] Heroes=" + p.getAliveHeroStates().size()
                        + " Monsters=" + p.getAliveMonsterStates().size()
                        + " Mana=" + p.getTotalMana() + "/" + p.getMaxMana());
                for (EntState hs : f.getAliveHeroStates()) {
                    System.out.println("  Hero " + hs.getEnt().getName(true)
                            + " HP=" + hs.getHp() + "/" + hs.getMaxHp()
                            + " Shield=" + hs.getShields()
                            + " IncomingDmg=" + hs.getIncomingDamage());
                }

                // Reroll twice with random locks (keep non-blank sides)
                for (int r = 0; r < 2; r++) {
                    List<EntState> alive = ctrl.getPresent().getAliveHeroStates();
                    boolean[] locks = new boolean[alive.size()];
                    for (int i = 0; i < alive.size(); i++) {
                        locks[i] = alive.get(i).getEnt().getDie().getCurrentSide()
                                .getBaseEffect().getType() != EffType.空白;
                    }
                    ctrl.rerollHeroes(locks);
                }

                // Execute actions greedily (prefer abilities & non-end-turn actions)
                int guard = 0;
                while (!ctrl.isBattleOver() && guard++ < 30) {
                    List<HeadlessBattleController.LegalAction> legal = ctrl.getLegalActions();
                    HeadlessBattleController.LegalAction chosen = legal.get(legal.size() - 1); // END_TURN fallback
                    for (HeadlessBattleController.LegalAction a : legal) {
                        if (a.kind != HeadlessBattleController.LegalAction.Kind.END_TURN) {
                            chosen = a;
                            break;
                        }
                    }
                    System.out.println("  -> Action: " + chosen);
                    ctrl.stepAction(chosen);
                    if (chosen.kind == HeadlessBattleController.LegalAction.Kind.END_TURN) {
                        break;
                    }
                }
            }
            System.out.println("\nBattle Result: " + (ctrl.isVictory() ? "VICTORY" : "LOSS"));

            // Print non-zero Stat objects from DungeonStatManager
            System.out.println("\n=== NON-ZERO STATS AFTER BATTLE ===");
            for (Stat s : ctrl.getContext().getStatsManager().getAllStats()) {
                if (s.getValue() != 0) {
                    System.out.println("  Stat: " + s.getName() + " = " + s.getValue()
                            + " (class=" + s.getClass().getSimpleName() + ")");
                }
            }

            // 2. Zero-animation throughput benchmark (200 battles across Normal config)
            int numBattles = 200;
            int totalSteps = 0;
            int wins = 0;
            int dmgCount = 0, shieldCount = 0, healCount = 0, manaCount = 0, spellCount = 0;
            long tStart = System.nanoTime();
            for (int b = 0; b < numBattles; b++) {
                HeadlessBattleController bc = new HeadlessBattleController(1000L + b);
                bc.startClassicRun(1, PartyLayoutType.基础); // Standard 5-color party (Yellow/Orange/Grey/Red/Blue)
                int stepGuard = 0;
                while (!bc.isBattleOver() && stepGuard++ < 300) {
                    List<HeadlessBattleController.LegalAction> legal = bc.getLegalActions();
                    HeadlessBattleController.LegalAction act = legal.size() > 1
                            ? legal.get(rng.nextInt(legal.size() - 1))
                            : legal.get(0);
                    if (act.kind == HeadlessBattleController.LegalAction.Kind.CAST_ABILITY) {
                        spellCount++;
                    } else if (act.kind == HeadlessBattleController.LegalAction.Kind.USE_DIE) {
                        EffType t = act.targetable.getDerivedEffects().getType();
                        if (t == EffType.伤害) dmgCount++;
                        else if (t == EffType.格挡) shieldCount++;
                        else if (t == EffType.治疗 || t == EffType.治疗与格挡) healCount++;
                        else if (t == EffType.魔力) manaCount++;
                    }
                    bc.stepAction(act);
                    totalSteps++;
                }
                if (bc.isVictory()) wins++;
            }
            long elapsedMs = Math.max(1L, (System.nanoTime() - tStart) / 1_000_000L);
            double sps = totalSteps * 1000.0 / elapsedMs;
            double bps = numBattles * 1000.0 / elapsedMs;
            System.out.println("\n=== BENCHMARK (" + numBattles + " battles) ===");
            System.out.printf("Total steps: %d | Elapsed: %d ms | Speed: %.1f steps/sec (%.1f battles/sec) | Random WinRate: %.1f%%%n",
                    totalSteps, elapsedMs, sps, bps, wins * 100.0 / numBattles);
            System.out.printf("Actions verified -> Attack: %d | Shield: %d | Heal: %d | Mana: %d | SpellCast: %d%n",
                    dmgCount, shieldCount, healCount, manaCount, spellCount);
        } finally {
            HeadlessBattleController.shutdown();
        }
    }
}
