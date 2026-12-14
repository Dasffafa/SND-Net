@echo off
setlocal

set "ROOT=%~dp0"
set "JAVA_HOME=D:\dragonwell-21.0.10.0.10+7-GA"
set "SND_GAME_DIR=%ROOT%snd"
set "CKPT_ARG="
if not "%~1"=="" set "CKPT_ARG=--ckpt "%~1""
set "SND_HUD_TTF=D:\TheCatistProjects\GodotGames\Radish_Pixel_Dungeon\build\gate-verification\modules\_desktop\resources\main\fonts\fusion_pixel_10px_zh_hans.ttf"
for /d %%D in ("%USERPROFILE%\.gradle\caches\modules-2\files-2.1\com.badlogicgames.gdx\gdx-freetype-platform\1.11.0\*") do if exist "%%D\gdx-freetype-platform-1.11.0-natives-desktop.jar" set "GDX_FREETYPE_NATIVE_JAR=%%D\gdx-freetype-platform-1.11.0-natives-desktop.jar"

if not exist "%JAVA_HOME%\bin\java.exe" goto missing_java
if not exist "%JAVA_HOME%\bin\javac.exe" goto missing_javac
if not exist "%SND_GAME_DIR%" goto missing_game
if not "%~1"=="" if not exist "%~1" goto missing_checkpoint
if not exist "%GDX_FREETYPE_NATIVE_JAR%" goto missing_freetype_native
if not exist "%SND_HUD_TTF%" goto missing_hud_ttf

cd /d "%ROOT%"

echo Compiling Live Advisor client...
"%JAVA_HOME%\bin\javac.exe" -encoding UTF-8 -cp "%SND_GAME_DIR%" -d build envs\HeadlessBattleController.java envs\HeadlessGymServer.java envs\LiveAdvisorLauncher.java
if errorlevel 1 goto compile_failed

:launch_advisor
set "PATH=%JAVA_HOME%\bin;%PATH%"
if "%~1"=="" (
    echo Starting SND-Net Live Advisor with latest checkpoint under H:\SND-Net-Data\checkpoints\
) else (
    echo Starting SND-Net Live Advisor with %~1
)
echo HUD is visible by default. Press F8 to hide or show it.
python -u -m snd_net.live_advisor --preset cpu_test %CKPT_ARG% --snd-dir "%SND_GAME_DIR%"
set "EXIT_CODE=%ERRORLEVEL%"
goto finish

:missing_java
echo ERROR: JDK 21 not found at %JAVA_HOME%
goto failed
:missing_javac
echo ERROR: javac not found under %JAVA_HOME%\bin
goto failed
:missing_game
echo ERROR: game directory not found at %SND_GAME_DIR%
goto failed
:missing_checkpoint
echo ERROR: checkpoint not found: %~1
goto failed
:missing_freetype_native
echo ERROR: libGDX FreeType native package not found at %GDX_FREETYPE_NATIVE_JAR%
goto failed
:missing_hud_ttf
echo ERROR: Fusion Pixel TTF not found at %SND_HUD_TTF%
goto failed
:compile_failed
echo ERROR: Java compilation failed.
goto failed

:failed
set "EXIT_CODE=1"
:finish
echo.
echo Live Advisor exited with code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
