# MeetFX — gesture memes + a vanishing act for video calls

Hold up a hand gesture on a Google Meet call and a meme of your choice pops up.
Turn a ✌️ peace sign on its side and you crumble into dust and **disappear** (the room shows through where you were).
Peace sign again and you're back.

It works as a virtual webcam, so it works in Meet, Zoom, Teams, Discord: anything that lets you pick a camera.

## One-time setup

1. **Install [OBS Studio](https://obsproject.com)** (free). It provides the "OBS Virtual Camera" device.
   You don't need to open OBS or keep it running.
2. **Double-click `run.bat`**. The first run installs everything (a minute or two).

## Using it in a call

1. Start `run.bat`. A preview window opens showing exactly what others will see
   (plus a status overlay that only you see, and the buttons).
2. **Step out of the shot for ~2 seconds** so MeetFX learns what your empty room looks like
   (or click **Capture background** and leave the shot during the countdown).
   This is what makes vanishing work. The status line turns green: *Background: ready*.
3. In Google Meet, switch your camera to **OBS Virtual Camera**:
   - **Before joining:** on the "Ready to join?" screen, click the camera dropdown under your video
     (it shows your current camera's name) and choose *OBS Virtual Camera*.
   - **In a call:** click the small **^** arrow next to the camera button in the bottom bar and choose
     *OBS Virtual Camera*. (Or **⋮ → Settings → Video → Camera**.)
   - Turn off Meet's own background blur/effects.
   - Don't see *OBS Virtual Camera*? Close Chrome completely and reopen it (it only looks for new
     cameras on startup).
4. Gesture away.

> Meet mirrors your *own* self-view, so meme text looks backwards to you.
> Everyone else sees it the right way round.

## Disappearing and coming back

- **Vanish:** show a **sideways** ✌️ (the two fingers pointing left or right), click **Disappear**,
  or press **Ctrl+Alt+D**.
- **Come back:** sideways ✌️ again, click **Come back**, or press **Ctrl+Alt+A**.

An upright ✌️ is a normal meme gesture now (put memes in `memes/peace/`). If the sideways one doesn't
register, check the preview: it draws the hand it sees. Raise your hand normally first and then turn
it sideways, palm towards the camera.
- **Re-capture the background:** click **Capture background** or press **Ctrl+Alt+B**, then leave the
  shot before the 3-second countdown ends.

The **Ctrl+Alt** shortcuts work in any app, so you can use them without leaving Meet.
**Pin on top** keeps the preview window above Meet, so the buttons are always one click away.

## Gestures

Hold a gesture for about half a second to fire it. The meme pops up next to your hand and stays there
for at least 3 seconds, and for as long as you keep holding.

| Gesture | Name / folder | Does |
|:-:|---|---|
| 👍 | `thumbs_up` | meme |
| 👎 | `thumbs_down` | meme |
| ✋ | `open_palm` | meme (0.8s hold: you do this a lot while talking) |
| ✊ | `fist` | meme (0.8s hold) |
| ☝️ | `pointing_up` | meme |
| 🫵 | `pointing_at_me` | meme: point at your own chest ("who, me?") |
| ✌️ | `peace` | meme (upright peace sign) |
| ✌️ sideways | `peace_sideways` | **vanish / come back** |
| 🤟 | `i_love_you` | meme |
| 👌 | `ok` | meme |
| 🤘 | `rock` | meme |
| 🤙 | `call_me` | meme |

### Two hands

| Gesture | Folder | Does |
|:-:|---|---|
| 🙏 | `begging` | palms pressed together, fingers up |
| 🫱🫲 | `time_out` | one flat hand horizontal, the other vertical touching it (a "T", like a referee) |

Both are found from the two hands' landmarks, so **both hands must be visible to the camera**. Hands
that overlap a lot (pressed palms, interlocked fingers) are the hardest thing for hand tracking, so if a
gesture is unreliable, try it a bit further from the camera, with the hands well lit, and see what the
preview draws on your hands.

### Face and hand-to-face

| Trigger | Folder | Fires when |
|---|---|---|
| sad | `sad` | you look down (head or eyes) **and** make a sad face: inner eyebrows up, lower lip pushed up, or mouth corners down (any one is enough) |
| surprised | `surprised` | eyebrows up, mouth open, eyes wide |
| side-eye | `side_eye` | your eyes go far to one side while your head keeps facing the camera |
| eyes closed | `eyes_closed` | both eyes shut for 1.5 seconds (not blinking, not looking down, not laughing) |
| thinking | `thinking` | a finger at your mouth or chin |

**MeetFX learns your normal face** during the first few seconds after it starts (and keeps updating
it from the last minute), and scores how far you are from it: 0 is your normal face, 1 is a clear
expression. That way a face that always *looks* a bit sleepy or surprised to the tracker doesn't
trigger anything. Face memes don't fire during those first seconds.

Face triggers also wait longer than hand gestures before firing and then rest for several seconds
(the `cooldown`), so they don't go off on every glance.

Turn all of this off with `enabled = false` under `[face]`.

### Calibrate: make it fit your face and hands (20 seconds, do it once)

Faces, hands and webcams all differ, so the built-in numbers are a guess. **Click Calibrate** under
the preview (or press `C`) and follow the instructions on screen. Each step gives you 3 seconds to
get ready, then records for 3 seconds:

1. your normal face, looking at the screen
2. head hanging down with a sad face
3. side-eye to your left, head still
4. side-eye to your right, head still
5. pointing at your chest with your index finger

MeetFX then sets each threshold halfway between your normal face and your pose. Calibration only
ever makes a trigger **easier** to fire than the built-in numbers, never harder. The console window
says what it found, and tells you if something couldn't be measured. For example, if your pointing
finger is hidden behind your hand, point a little from the side like in the meme. The results are
saved in `calibration.json` and used every time MeetFX starts; calibrate again any time, or delete
the file to go back to the numbers in `config.toml`. It only records numbers, never pictures (a copy
of them goes to `logs/`).

If your sad face barely registers on the tracker, the calibration makes **looking down alone**
count as sad, the way you looked down during step 2. Glancing down with just your eyes won't fire
it, but tilting your head like that at the keyboard will.

**Press `F` in the preview window** to see the live numbers behind the face triggers and "pointing
at me": each score next to the number it needs (*sad 0.62 / 0.35*), plus what's holding it back.
You can also fine-tune them by hand under `[face]` in `config.toml` (lower = fires more easily).

## Other people in the shot

MeetFX **concentrates on one person: you.**

- **Who "you" is:** the face closest to the camera. MeetFX then sticks with that person, so someone
  leaning in for a moment doesn't take over. If you leave, it follows whoever is left. When you come
  back and you're clearly closer to the camera, it switches back to you after about 2 seconds.
- **Your hands only:** a hand counts if it's nearer to you than to anyone else, and within arm's
  reach. Other people's gestures, even a sideways peace sign, do nothing.
- **Only you vanish:** other people stay visible when you disappear. That works best when they're
  not touching or overlapping you.
- **Your face only:** face memes react to your face, not theirs.

In the preview, a green **you** box marks who's being followed, and other people get a grey
**ignored** box. Their hands are drawn faintly, with no labels.

Turn it off with `enabled = false` under `[focus]` in `config.toml` to let everyone join in.

## Picking your memes

Drop files into `memes/<trigger>/` (the folder names are the ones in the tables above):

- **Pictures:** PNG (transparent ones look great), JPG, WebP
- **Animated:** GIF, animated WebP
- **Videos:** MP4, WebM, MOV (silent: put a sound file next to it, see below)

Put several files in one folder and you get a different one each time. Some folders start with a
`sample_sticker.png` placeholder; delete it once you've added your own. An empty folder means that
trigger does nothing. New files are picked up while MeetFX is running.

Your own memes and sounds are never uploaded to GitHub: `.gitignore` keeps everything in `memes/`
on your computer except the folders and the sample stickers. Most memes are other people's pictures.

Memes are big by default (`size = 0.7`, i.e. 70% of the video height). Change it under `[memes]`, or
for one trigger with a `[memes.thumbs_up]` section.

**Green-screen memes** (explosions, "deal with it" glasses...): turn on `green_screen` for that gesture
in `config.toml` and the green gets cut out.

## Sound effects

Put **sound files** (`.mp3`, `.wav`, `.ogg`, `.flac`, up to a minute each) in the same folders:

- A sound with the **same name as a meme** plays with that meme: `noice.png` + `noice.mp3`.
- A sound that matches no meme plays with any meme in that folder (one picked at random).
- A folder with only a sound plays just the sound.

**You hear them straight away** on your speakers/headphones. Run
`.venv\Scripts\python -m meetfx --list-audio` to see your outputs, and set `speakers` under `[sound]`
to pick one (or `"off"`).

**Getting sounds into the call.** A camera carries no audio, so the people in your call only hear a
sound if it goes into your *microphone* path. That takes a virtual audio cable:

1. Install **VB-CABLE** (free) from <https://vb-audio.com/Cable/>, then restart Windows.
2. Windows **Sound settings → More sound settings → Recording → Microphone → Properties → Listen**:
   tick *Listen to this device* and play it through **CABLE Input**. (This is what sends your voice
   into the cable too.)
3. In `config.toml` set `call_device = "CABLE Input"`.
4. In Google Meet, set your **microphone** to **CABLE Output**.

Now your voice and the effects both reach Meet. If the effects sound faint or cut off, turn off Meet's
*noise cancellation* (Settings → Audio): it treats non-speech sounds as noise. Wear headphones, or
Meet will pick your speakers back up as an echo.

## Settings

Everything lives in `config.toml` (restart MeetFX after editing). A few examples:

```toml
# a full-screen green-screen video on thumbs down
[memes.thumbs_down]
position = "fullscreen"
green_screen = true

# a meme in the corner instead of above your hand
[memes.thumbs_up]
position = "top-right"
size = 0.35

# invisible only while you hold the sideways peace sign, with a simple fade
[disappear]
mode = "hold"
style = "fade"
```

Positions: `hand` (pops up next to your hand), `center`, `top`, `bottom`, `left`, `right`, `top-left`,
`top-right`, `bottom-left`, `bottom-right`, `fullscreen`.

The Ctrl+Alt shortcuts can be changed under `[controls]`.

## Buttons and keys

| Button | Key in the preview | Anywhere (even in Meet) |
|---|---|---|
| Capture background | `B` | `Ctrl+Alt+B` |
| Disappear | `D` | `Ctrl+Alt+D` |
| Come back | `A` | `Ctrl+Alt+A` |
| Calibrate (press again to cancel) | `C` | |
| Pin on top | `P` | |

Other keys in the preview window: `G` pause all triggers (for the serious part of the meeting),
`T` fire the next meme (cycles through every trigger that has something in its folder, handy for
trying out memes and sounds), `1`–`9` fire a specific one, `F` show the face numbers, `Space` clear
memes and stop sounds, `M` mirror the preview, `H` hide the status overlay, `Q` quit. They work on
the Russian keyboard layout too.

## Tips for a clean vanish

- Keep the webcam still. If you bump it, press `B` and step out again.
- Capture the background in the lighting you'll use. MeetFX corrects for the camera's auto-exposure,
  but big lighting changes are best fixed by re-capturing.
- Your shadow and reflections don't vanish. Spooky, but expected.

## Troubleshooting

- **"Virtual camera not available"**: install OBS. If it's installed and still not found, open OBS once,
  click *Start Virtual Camera*, then *Stop*, close OBS, and restart MeetFX.
- **Meet shows black or the OBS logo**: MeetFX isn't running. Start `run.bat`.
- **"Couldn't open camera"**: close other apps that use the webcam (the Camera app, another call),
  or set `index = 1` under `[camera]` if you have several webcams.
- **Gestures don't register**: keep your whole hand in the shot, palm toward the camera, in decent light.
  The preview overlay shows what it sees. Lowering `min_confidence` makes it more eager.
- **Memes fire by accident**: raise `hold_time` (globally or for one gesture), or press `G` to pause.
  For face triggers, raise the number under `[face]` (press `F` to see the scores).
- **A face meme or "pointing at me" never fires**: click **Calibrate** first. If it still doesn't,
  press `F`, do the pose, and see which number falls short; lower it under `[face]`.
  "Pointing at me" needs your pointing finger visible to the camera: point a little from the side.
- **No sound**: check `sound enabled` and the "Sound effects play on" line printed at startup, and that
  the sound file is in a trigger's folder (or use `T` to test). Sounds only reach the call with a virtual
  audio cable, see *Sound effects*.
- **Laggy or choppy video**: check the top line of the status overlay. "camera 30 fps" is normal. If the
  camera number is low, it's the webcam (dim light makes webcams slow down); try `width = 960`,
  `height = 540` under `[camera]`.
- **A Ctrl+Alt shortcut doesn't work**: another app may already use it (MeetFX says so when it starts).
  Pick a different one under `[controls]`.

## How it works

`meetfx/` reads the webcam on a background thread. For every frame it:

1. runs MediaPipe's **gesture recognizer** (7 built-in gestures; `ok`, `rock` and `call_me` are worked
   out from the 21 hand landmarks in `gestures.py`),
2. runs MediaPipe's **face landmarker** for expressions and head tilt (`face.py`),
3. combines what hands and face show into a list of active triggers (`triggers.py`; two-hand shapes
   are `classify_pair` in `gestures.py`),
4. runs MediaPipe **selfie segmentation** to find you,
5. keeps a model of the **empty room** (captured whenever nobody's in shot, adjusted for exposure,
   with never-seen gaps filled by inpainting) and blends it over you when you're invisible (`vanish.py`),
6. draws the memes and plays their sounds (`memes.py`, `sound.py`) and sends the frame to OBS Virtual
   Camera via `pyvirtualcam`.

The calibration lives in `calibrate.py`. Telling people apart: the face tracker picks and follows one
face (`FaceDetector._choose` in `face.py`), `triggers.your_hands` keeps only that person's hands, and
`vanish.your_region` limits who disappears.

Run it manually with `.venv\Scripts\python -m meetfx`. Options: `--camera N`, `--no-vcam`,
`--no-preview`, `--list-audio`, and `--source some_video.mp4` to try it on a video file instead of the webcam.
