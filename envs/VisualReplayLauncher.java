import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3Application;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3ApplicationConfiguration;
import com.badlogic.gdx.utils.JsonReader;
import com.badlogic.gdx.utils.JsonValue;
import com.tann.dice.Main;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.effect.targetable.DieTargetable;
import com.tann.dice.gameplay.effect.targetable.Targetable;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.save.SaveState;
import com.tann.dice.platform.audio.DefaultSoundHandler;
import com.tann.dice.platform.control.desktop.ItchControl;
import com.tann.dice.screens.dungeon.DungeonScreen;
import com.tann.dice.util.tp.TP;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/**
 * 非侵入式游戏内视觉回放启动器（完全独立于 snd 源码目录）。
 * 启动真实桌面游戏窗口，按 .replay.json 逐回合加载 SaveState 并播放出骰/施法动画，便于录制 AI 进步视频。
 *
 * 用法：
 *   java -cp build:$SND_GAME_DIR VisualReplayLauncher replays/best_lvl18_u500.replay.json [stepDelayMs]
 */
public class VisualReplayLauncher {

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("Usage: VisualReplayLauncher <path/to/file.replay.json> [delayMs=700]");
            System.exit(1);
        }
        Path replayPath = Paths.get(args[0]);
        long delayMs = args.length >= 2 ? Long.parseLong(args[1]) : 700L;

        String raw = Files.readString(replayPath, StandardCharsets.UTF_8);
        JsonValue root = new JsonReader().parse(raw);
        String title = root.getString("title", "SND-Net Visual Replay");
        JsonValue eventsArr = root.get("events");
        List<JsonValue> events = new ArrayList<>();
        if (eventsArr != null) {
            for (JsonValue ev = eventsArr.child; ev != null; ev = ev.next) {
                events.add(ev);
            }
        }
        System.out.println("[VisualReplay] Loaded " + events.size() + " events from " + replayPath);

        // 后台线程按固定节拍把回放指令投递到 libGDX 主渲染线程
        ScheduledExecutorService exec = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "SND-Replay-Stepper");
            t.setDaemon(true);
            return t;
        });

        final int[] cursor = {0};
        final boolean[] started = {false};
        exec.scheduleWithFixedDelay(() -> {
            if (Main.self() == null || Main.atlas == null) return;
            if (!started[0]) {
                started[0] = true;
                System.out.println("[VisualReplay] Game initialized. Starting playback...");
                return;
            }
            if (cursor[0] >= events.size()) {
                Gdx.app.postRunnable(() -> Gdx.graphics.setTitle(title + " | [回放结束]"));
                exec.shutdown();
                return;
            }
            JsonValue ev = events.get(cursor[0]++);
            Gdx.app.postRunnable(() -> applyEventOnRenderThread(title, ev));
        }, 1500L, delayMs, TimeUnit.MILLISECONDS);

        Lwjgl3ApplicationConfiguration cfg = new Lwjgl3ApplicationConfiguration();
        cfg.setForegroundFPS(60);
        cfg.setIdleFPS(60);
        cfg.setWindowedMode(1280, 760);
        cfg.setBackBufferConfig(8, 8, 8, 8, 16, 0, 16);
        cfg.setTitle(title);
        new Lwjgl3Application(new Main(new DefaultSoundHandler(), new ItchControl(), false), cfg);
    }

    private static void applyEventOnRenderThread(String title, JsonValue ev) {
        String type = ev.getString("t", "");
        if ("STATE".equals(type)) {
            int lvl = ev.getInt("lvl", 1);
            int turn = ev.getInt("turn", 1);
            String paste = ev.getString("paste", "");
            if (!paste.isEmpty()) {
                SaveState ss = SaveState.loadPasteModeString(paste, true);
                if (ss != null) {
                    ss.start();
                    Gdx.graphics.setTitle(title + " | 第 " + lvl + " 关 Turn " + turn);
                }
            }
            return;
        }

        String text = ev.getString("text", "");
        float val = ev.getFloat("val", 0f);
        float pwin = ev.getFloat("pwin", 0f);
        Gdx.graphics.setTitle(String.format("%s | V=%+.3f P_win=%.1f%% | %s", title, val, pwin * 100f, text));
        System.out.println(String.format("[Replay] V=%+.3f P_win=%.1f%% | %s", val, pwin * 100f, text));

        if (!"TARGETING".equals(type)) {
            return;
        }
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null || ds.getFightLog() == null || ds.targetingManager == null) return;

        int kind = ev.getInt("kind", 2);
        if (kind == 2) {
            // END_TURN: 下一个 STATE 事件会直接同步下一回合，这里仅做短暂视觉停顿
            return;
        }

        Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
        if (present == null) return;

        List<EntState> heroes = present.getStates(true, null);
        List<EntState> monsters = present.getStates(false, null);

        Targetable targetable = null;
        int src = ev.getInt("src", 0);
        if (kind == 0) {
            if (src >= 0 && src < heroes.size()) {
                Hero h = (Hero) heroes.get(src).getEnt();
                targetable = h.getDie().getTargetable();
            }
        } else if (kind == 1) {
            List<Ability> avail = new ArrayList<>();
            for (TP<Ability, Boolean> tp : SpellUtils.getAvailableSpells(present)) {
                if (present.isAbilityAvailable(tp.a)) {
                    avail.add(tp.a);
                }
            }
            if (src >= 0 && src < avail.size()) {
                targetable = avail.get(src);
            }
        }
        if (targetable == null) return;

        Ent tgtEnt = null;
        int tt = ev.getInt("tgt_type", 0);
        int ti = ev.getInt("tgt_idx", -1);
        if (tt == 1 && ti >= 0 && ti < heroes.size()) {
            tgtEnt = heroes.get(ti).getEnt();
        } else if (tt == 2 && ti >= 0 && ti < monsters.size()) {
            tgtEnt = monsters.get(ti).getEnt();
        }

        ds.targetingManager.target(tgtEnt, targetable);
    }
}
