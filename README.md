# vhs-concert-remaster

Local CLI and web UI that restores, separates, bandwidth-extends and stereo-upmixes archival VHS
recordings of solo piano and orchestral concerts. Everything runs on your machine.

It builds on existing open-source models rather than new architectures:

| Job | Library / weights |
| --- | --- |
| Stem separation | [pymss](https://github.com/pymss-project/pymss) (MSST inference) running **MVSep Mega 53 Stems** BS-Roformer ([oulianov/mvsep_mega_53](https://huggingface.co/oulianov/mvsep_mega_53), or the single-instrument checkpoints in [noblebarkrr/BS-Roformer-MVSep-Mega-53-stems](https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems)) |
| Hiss reduction | [DeepFilterNet 3](https://github.com/Rikorose/DeepFilterNet), with a built-in spectral reducer as the music-safe fallback (see below) |
| Bandwidth extension | [AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) |
| Filters, convolution, dynamics | scipy, soundfile, [pedalboard](https://github.com/spotify/pedalboard) |

## Install

Requires [uv](https://docs.astral.sh/uv/) and `ffmpeg` on `PATH`. Python 3.11 is pinned (DeepFilterNet's
native core has no wheels for newer versions; uv downloads 3.11 for you).

```sh
uv sync
uv run concert-remaster doctor     # shows the device (CUDA / Apple MPS / CPU), ffmpeg and engine versions
```

On Windows/Linux the CUDA 12.8 build of PyTorch is installed (works on RTX 50-series). First use
downloads the models: Mega 53 (1.3 GB, into `./models`, SHA-256 verified), AudioSR (about 6 GB, into
the Hugging Face cache) and DeepFilterNet 3 (a few MB). Budget roughly 15 GB of disk in total.

**Run the commands from inside this folder.** `uv run concert-remaster …` only finds the program when the
current directory is the project (anywhere else uv reports `Failed to spawn: concert-remaster`). To start
it from another folder use one of:

```sh
uv run --project path/to/vhs-concert-remaster concert-remaster gui
path	ohs-concert-remaster\concert-remaster.cmd my_tape.mp4 --preset solo-piano      # Windows wrapper for the CLI
```

or double-click **`Concert Remaster.cmd`** to open the desktop app. Models and results are written to
`./models` and `./output` of the folder you start from (`--models-dir`, `-o` change that).

## Desktop app (Qt)

```sh
uv run concert-remaster gui                       # or: concert-remaster gui output/my_tape  to reopen a result
```

A native window (PySide6) with the whole workflow:

- Drop a capture on the window or browse, choose a preset and options, press **Remaster**, and follow the five stages.
- **A · Original VHS / B · Remastered** play the exact files; the original is raised to the master's
  loudness by default so the comparison is fair.
- **Live mixer**: strips for Piano, Strings, Winds/Brass, Percussion and Hall Ambience with Solo/Mute,
  Volume, Pan and AI enhance, plus stage width, hall RT60 / early-reflection width and residual level.
  It runs the same processing as the offline mix in real time (`engine.py`), reading the stems from disk
  block by block, so changes are heard within about a third of a second and long recordings do not need
  more memory. Only bus compression and limiting are left out.
- **Stage** and **Tracks** (buttons at the top right of the mixer show or hide each):
  - *Stage*: a wooden concert stage seen from above with the audience in front. Every instrument is
    an icon; drag it left/right to pan and towards the back for more hall, and turn the mouse wheel
    over it to change its width (the patch of light it stands on). Instruments that are muted, not
    soloed or nearly silent are faded.
  - *Tracks*: the multitrack view of an audio editor. One coloured waveform per instrument on a shared
    time ruler, drawn at the track's current volume and to one common scale, so a quiet instrument
    looks quiet. Click or drag in the waveforms to move the playhead; **S** and **M** in the track
    header solo and mute. Waveforms are read in the background and kept in `work/peaks`.
  - Clicking an instrument on the stage or a track header highlights its mixer strip, its icon and its
    track together. **Space** starts and stops playback.
- Every strip also has **Width** and **Register** (see *Stereo from a mono instrument* below).
- **Separation effort** (Fast / Normal / High / Best) next to the instrument list: see below.
- **Render master** writes the master and stems with the current settings (a couple of seconds per
  minute of audio at most); **Export all (ZIP)** and **Open output folder** hand over the files.
- **Open previous result…** reopens any `output/<name>` folder to mix it again without reprocessing.

## CLI

```sh
uv run concert-remaster input_vhs.wav --preset orchestra-piano --stereo-width 0.8 --hall-reverb 0.2 --piano-boost 2.0
```

Input can be audio or video (`.mp4 .mkv .avi .mov …`; the first audio track is extracted with ffmpeg).
Output goes to `output/<name>/`:

```
<name>_remaster.wav / .flac      24-bit 48 kHz stereo master
stems/<name>_<stem>.wav          processed stereo stems: piano, strings, winds_brass, percussion,
                                 residual, hall_ambience (they sum to the master before bus dynamics)
report.json                      what was detected and applied
work/                            cached stage results (original, cleaned, dry and super-resolved stems)
```

Stages 1–3 are cached in `work/`. Re-running with different stage 4–5 settings (width, pan, hall,
gains) only redoes the mix, which takes seconds. `--force` redoes everything.

Useful flags (`--help` lists all):

| Flag | Meaning |
| --- | --- |
| `--preset orchestra-piano \| orchestra \| orchestra-seated \| piano-strings \| jazz-band \| solo-piano`, `--stems …` | stem set and stage layout (`concert-remaster presets` prints them) |
| `--vocals` | also extract a vocals stem (choir / soloist) |
| `--hum auto\|50\|60\|off`, `--highpass 30`, `--tone auto\|on\|off`, `--tone-amount 0.75` | stage 1 filters and tonal restoration |
| `--denoiser auto\|deepfilternet\|spectral`, `--denoise-db 14`, `--no-denoise` | hiss reduction |
| `--separation-effort fast\|normal\|high\|best` | how thoroughly the stems are separated (see *Separation effort*) |
| `--stage2 mega\|per-stem`, `--residual-db -6` | separation backend; level of the unclassified residual above 180 Hz (`-100` discards it; lower it for a noisy audience) |
| `--sr-cutoff HZ`, `--sr-ceiling HZ` | where the generated highs begin (default: measured) and where they stop (default: no limit) |
| `--no-superres`, `--sr-order before\|after`, `--sr-amount 0.7`, `--sr-steps 50`, `--sr-batch 2`, `--enhance piano=0.6` | AudioSR: before or after separation, amount, steps, chunks per GPU batch, per-stem wet/dry (order `after` only) |
| `--stereo-width 0.8`, `--pan piano=-0.1 winds_brass=0.15` | stage width and positions (−1 … +1) |
| `--hall-reverb 0.2`, `--hall-rt60 2.1`, `--hall-er-width 0.8`, `--hall-ir my_hall.wav` | concert hall |
| `--piano-boost 2.0`, `--gain strings=1.5`, `--no-compressor`, `--peak -1` | balance and master |

## Web UI

The same workflow in a browser, for when the machine with the GPU is not the one you sit at.

```sh
uv run concert-remaster ui          # http://127.0.0.1:7861
```

Drop in a capture, pick a preset, and watch the five stages. When it finishes you get:

- **A/B**: Original VHS vs Remastered master (the exact files), plus a **Live mixer** mode. The original
  is raised to the master's loudness by default so the comparison is fair; untick *Match A to B loudness* to hear the raw level.
- **Mixer strips** for Piano, Strings, Winds/Brass, Percussion and Hall Ambience with Solo/Mute,
  Volume, Pan and AI-enhance sliders, and global stage width / hall RT60 / early-reflection width.
  The live mixer plays the separated stems through Web Audio so changes are heard immediately; it
  approximates the widening and skips bus compression.
- **Render master** applies the mixer settings exactly (stages 4–5 only), then B plays the new master.
- **Download all (ZIP)**: master WAV + FLAC, all stems and the report.

## Input formats, CUE sheets and MP3 export

- **Formats.** WAV, FLAC and AIFF are read directly; everything else ffmpeg can decode goes through
  ffmpeg: MP3, AAC/M4A, Ogg, Opus, Monkey's Audio (`.ape`), WavPack (`.wv`), TTA, Musepack, ALAC, and
  the audio track of video files.
- **CUE sheets.** An album stored as one long file plus a `.cue` index can be opened directly. In the
  desktop app, open or drop the `.cue` and pick the track from the list. On the command line:

  ```sh
  uv run concert-remaster album.cue                      # lists the tracks
  uv run concert-remaster album.cue --track 3            # remasters track 3
  uv run concert-remaster album.cue --track all          # every track, one after another
  ```

  The chosen track is first cut out losslessly as FLAC (sample rate and bit depth kept) into
  `output/_cue/<album>/`, then processed like any other file. A sheet that still names the original
  `.wav` is matched to the compressed album next to it. Sheets in UTF-8, UTF-16 and the Windows
  Western or Cyrillic code pages are read; several album files in one sheet are supported.
- **MP3 export.** `--mp3` also writes the master as a 320 kbps MP3 (`--mp3 192` for another bitrate).
  In the desktop app, **Export MP3…** saves the rendered master as MP3; it is included in the ZIP when
  it exists. The WAV and FLAC masters remain the reference: MP3 is for sharing.

## Choosing the instruments

Tell the app what is in the recording before it starts. In the desktop app, pick a preset and untick
instruments under **Instruments in this recording**; on the command line use `--stems`:

```sh
uv run concert-remaster concerto.flac --preset piano-strings                                  # piano, violins, violas, cellos, basses
uv run concert-remaster symphony.wav --preset orchestra-seated --stems violins violas cellos basses strings flutes oboes horns timpani
```

- Only the chosen stems are extracted. Anything else that plays ends up in the residual (mixed at
  -6 dB by default), so untick only what is really absent.
- A chosen stem that turns out to be empty (more than 35 dB below the loudest stem) gets no file and no
  mixer strip; its faint leakage is returned to the residual, so the stems plus residual still add up
  to the cleaned recording. `empty_stem_db` in the config changes the threshold.
- `jazz-band` lays out a combo on a club stage: drums centre back, double bass beside them, piano left,
  guitar right, saxophone and clarinet left of centre, trumpet and trombone right of centre (with a
  *Brass (section)* stem for other brass), violin front left, plus organ and vibes; add vocals with
  `--vocals`. It uses a small, fairly dry room (10% wet, 1.0 s) instead of a concert hall. Untick what
  the band does not have.
- `piano-strings` is the preset for a keyboard concerto with string orchestra: the strings are split
  into violins, violas, cellos and double basses and seated, with a *Strings (section)* stem for whatever
  the four did not claim.

## Using the score to separate the instruments

A separator hears timbre, so it cannot tell the violas from the violins of one section (on a real
string-orchestra clip it gave nearly the whole section to "violins"). The score can: it says which
notes each instrument plays, and notes are frequencies.

```sh
uv run concert-remaster concerto.flac --preset piano-strings --score concerto.mid
```

In the desktop app use **Score (MIDI)…** in the Recording box before pressing Remaster.

What happens (`stages/score.py`):

1. The MIDI score is read, one track per instrument. Tracks are matched to stems by name ("Violino I",
   "Viola", "Violoncello", "Contrabass", "Flute", "Corno" …) and otherwise by MIDI program. When the
   score has separate "Violin I" and "Violin II" tracks and the *Violins I* / *Violins II* stems are
   ticked (they are by default in `piano-strings` and `orchestra-seated`), each gets its own stem,
   placed 75% and 60% left, and they replace the single Violins stem. Only a score can do this: the
   two groups sound the same and differ only in their notes.
2. The score is aligned to the recording by dynamic time warping of pitch content, because a
   performance never keeps the written tempo. The report shows how well they match (0–1) and how the
   performance's duration compares with the score's. Below 0.45 the score is rejected and not used.
3. For every aligned note a mask is drawn over its fundamental and overtones. The section stem from
   the separator (Strings, Winds/Brass) is then divided among its instruments by those masks. What the
   score does not account for stays in the section stem, so the parts still add up to the section.

Requirements and limits:

- The score must be **MIDI** (`.mid`), with a separate track per instrument. MuseScore and other
  notation programs export it from MusicXML or their own files. A PDF or scan has to be turned into
  notation first (optical music recognition, e.g. Audiveris); that step is not part of this app.
- It must be the same piece in the same key, with the same repeats and cuts as the performance.
- Only instruments inside a section stem are divided (strings, winds/brass). The section stem is what
  the score divides, so it is added automatically when a score is used, even if it was left unticked;
  what remains of it afterwards is the part the score did not account for. The piano and other stems
  are left as the separator made them.
- Without a score, ticking Violins I / II extracts the single Violins stem instead.
- Instruments playing the same notes in unison or octaves share the same frequencies and cannot be
  told apart by any score; they are divided evenly.
- The score may be longer than the recording (a whole concerto against one recorded movement) or
  shorter; the matching part is found automatically, then note timing is refined against the onsets
  actually heard.
- Measured on a synthetic string quartet with identical timbres and an uneven tempo: each instrument
  went from −5 dB (buried in the section) to about +5 dB signal-to-distortion.
- Tried on one real pair (a 1957 recording of Bach's BWV 1052, first movement, with a MIDI of the whole
  concerto): the first movement was located on its own, match 0.80. The division by the notes alone was
  preferred by ear over a variant that also weighed in the separator's per-instrument guesses, so that
  variant was dropped. Cellos and double basses doubling at the octave remain hard to tell apart.

## A clean reference recording of the orchestra

If a clean recording of the orchestral part exists (an accompaniment / minus-one track, or any recording
of the same movement without the soloist), it can carry the orchestral sound that a damaged recording
lost, the way a reference photograph guides the restoration of an old print.

```sh
uv run concert-remaster concert.mp3 --preset orchestra-seated --score concerto.mid --reference orchestra_only.mp3
```

In the desktop app: **Reference recording…** in the Recording box. What happens (`stages/reference.py`):

1. The soloist's stem is taken out of the performance, and the reference is aligned to what remains by
   dynamic time warping of pitch content, with rests matched to rests.
2. The alignment is refined window by window until the two loudness contours coincide (on a degraded
   recording that is far more dependable than matching individual note attacks).
3. The reference is time-warped piece by piece onto the performance's timing and re-tuned to its pitch
   (Rubber Band, through pedalboard), then levelled to the orchestra it stands in for.
4. Every five seconds its pitch content is compared with the performance; where the match falls below
   0.65 the reference is faded out, so a stretch that failed to align is never mixed in.

It appears in the mixer as **Reference orchestra**, in its own real stereo, starting 3 dB below the
level of the orchestra it replaces. The orchestra stems separated from the performance are muted: two
orchestras playing the same notes a few hundredths of a second apart sound doubled. They stay in the
mixer, and `--reference-duck 8` keeps them, turned down, instead. Nothing is generated: this is a
second, real recording fitted to the first. The piano (or other soloist) still comes from the performance.

**Tempo.** Following the alignment exactly makes the reference lurch (its speed changed by 12% on
average, up to 35%, from one six-second stretch to the next). So the tempo map is smoothed: within each
orchestral phrase the tempo may only drift over several seconds (`--reference-smooth 4`), no stretch may
run more than 30% off the overall tempo, and timing may jump only between phrases, where the reference
is silent. Larger values give a steadier orchestra and a looser ensemble with the soloist; 0 follows
the alignment exactly.

For just the soloist plus the reference:

```sh
uv run concert-remaster concert.mp3 --preset orchestra-seated --stems piano --reference orchestra_only.mp3     --residual-db -100 --residual-bass-hz 0
```

Measured on a 2006 concert recording (64 kbps MP3) with a studio accompaniment track: match 0.90, the
concert 8% faster and 12 cents flatter than the track, the track used in 83% of its playing time, and the
tempo smoothed over 4 s the orchestras stay within 80 ms of each other in 14 of 18 measured windows
(median 35 ms, up to 0.22 s in the other four). In the solo passages the piano stem holds all but 1.3 dB
of the cleaned recording. Whether the two recordings blend convincingly is a listening judgement.

## Saving and reusing mix settings

Once a recording sounds right, keep its settings for the next one.

- **Desktop app:** *Save mix settings…* in the mixer stores the positions (pan, depth, width, register
  tilt), levels, mutes, AI-enhance amounts, the hall, stage width, residual level and master settings
  under a name. For a new recording choose that name under **Mix settings** in the Recording box before
  pressing Remaster: it also restores the preset and the instruments that were ticked. *Load mix
  settings…* applies a saved mix to the recording that is open; press Render master afterwards.
- **Command line:** `--save-mix "Bach concertos"` saves this run's settings, `--mix "Bach concertos"`
  applies them (flags you type still win), and `concert-remaster presets` lists what is saved.

```sh
uv run concert-remaster concerto_1.flac --preset piano-strings --pan violins=-0.5 --hall-reverb 0.15 --save-mix "Bach concertos"
uv run concert-remaster concerto_2.flac --mix "Bach concertos"
```

Mixes are small JSON files in `<your home folder>/.concert-remaster/mixes`; a `.json` path works wherever a
name does, so they can be copied to another machine. Instruments are matched by name: a saved mix applied
to a recording with other instruments sets the ones they share and leaves the rest alone. A mix stores no
audio and nothing about the recording it was made on.

## Seated orchestra: split by instrument and place on the stage

```sh
uv run concert-remaster mono_orchestra.wav --preset orchestra-seated
```

For a mono orchestral recording this preset cleans it, splits it into 18 stems and seats them in the usual
layout seen from the audience: violins left, violas and cellos right of centre, double basses far right,
flutes / oboes / clarinets / bassoons in the middle, horns back left, trumpets / trombones / tuba back right,
timpani and percussion at the back, harp left, piano front. Then the hall is added and everything is remixed.

- **Nothing is lost when an instrument is not recognised.** Each family also has a *section* stem
  (`Strings (section)`, `Winds/Brass (section)`, `Percussion`) holding the family's sound minus its
  individual instruments, so the instruments plus the section always add up to the whole family.
- **Stage view** (desktop app): the orchestra from above. Drag an instrument left/right to pan it and
  towards the back for more hall; the Pan, Depth and Width sliders in its strip follow. Colours are
  families, faded icons are stems that are nearly silent in this recording.
- **Register** (every strip; formerly `Low->right` on string stems): sends a stem's low notes to one
  side and its high notes to the other without changing the mono sum. It exists because of the
  limitation below, and it is also how a piano gets its width (next section).
- **AudioSR** runs once per family on the whole section (three passes, not eighteen) and the generated
  high band is added to the section stem.

**Limitation measured on a real string-orchestra clip:** the model labels almost the whole string section
as "violin" (violas came out 15 dB lower, cellos 17 dB, basses 28 dB). So the string image comes mainly
from the Violins stem's position and its register tilt, not from four cleanly separated sections. Check
the stem levels in the report and move things in the stage view accordingly.

Run on a 40 s string-orchestra clip degraded to VHS quality (without AudioSR): 30 s of processing; the
master came out with the lows right of centre and the highs left of centre, as intended. How convincing
that image is has not been judged by ear.

## Stereo from a mono instrument

A separated stem is mono: the model cannot recover where inside a piano a note came from. Two controls
in every strip make a wide instrument out of it, and neither changes what you hear in mono:

- **Width** adds a decorrelated copy to the sides, so the instrument occupies a stretch of the stage
  instead of a point. It is deliberately gentle (see *Things worth knowing*).
- **Register** spreads the instrument's own range across the stage in three bands (below 250 Hz,
  250 Hz to 1 kHz, above 1 kHz). `low L` puts the bass on the left and the treble on the right, which
  is a piano heard from the player's seat; `low R` is a string section with the violins on the left
  and the basses on the right. The spread is centred on the instrument's pan position.

The `solo-piano` preset starts at `low L 50%` and `jazz-band` at `low L 40%`. The concerto presets
leave the piano's Register off: seen from the hall, a concert grand stands sideways and its registers
do not line up left to right. Set it per recording, and save it with the mix settings.

This is a frequency split, not a note split: a low note's overtones above 1 kHz go with the treble.
On a piano that is close to what a pair of microphones over the strings hears, but it is an effect,
not a reconstruction.

## Separation effort

`--separation-effort fast | normal | high | best`, or **Separation effort** in the desktop app.

The model hears the recording through 20-second windows. Effort decides how much consecutive windows
overlap, and whether each window is also separated in flipped copies whose results are averaged:

| Effort | Window overlap | Flipped copies | Time (model part) |
| --- | --- | --- | --- |
| `fast` | 1/4 | no | about 2/3 |
| `normal` (default) | 1/2, the model's own setting | no | 1 |
| `high` | 3/4 | no | about 2x |
| `best` | 3/4 | yes: channels swapped, polarity inverted | about 6x |

More overlap means every moment is judged in more contexts and the seams between windows are averaged
out; the flipped copies average out part of the model's random error. It costs time in proportion and
no extra memory. Expect a refinement, not a different result: on a 45-second excerpt of a string-jazz
recording, `high` differed from `normal` by 21 to 30 dB below the stems' own level and `best` barely
further, `fast` by 17 to 24 dB. Whether that is audible has not been judged by ear. Changing the effort
redoes the separation; the cleanup before it is reused.

## Keeping the generated highs even

AudioSR works on ten-second chunks and decides afresh in each how much to write, so one passage can
come out brilliant and the next dull. Three things keep that in check:

- **Moment-by-moment levelling (always on).** The level of the real octave just below the cut-off is
  followed through the recording, second by second. The generated octave above it may be as loud as
  an orchestral spectrum implies for that moment and is turned down wherever it exceeds that. It is
  never turned up, so a passage where AudioSR wrote little stays as it is: this removes the
  overdone moments, it does not make every moment equally bright. A quiet passage also no longer gets
  as much new "air" as a loud one. Afterwards the single whole-file limit is applied as before.
- **Cut-off** (`--sr-cutoff HZ`, *new highs from* in the app): where the generated highs begin. By
  default this is measured once for the whole recording (where its own content ends) and used
  throughout. Set it by hand when the measurement is wrong for your recording; everything below it is
  always the original.
- **Ceiling** (`--sr-ceiling HZ`, *up to* in the app): nothing is generated above this frequency. Use
  it when the top of the new band sounds artificial or hissy, for example `--sr-ceiling 12000`.

Both frequencies are fixed for the whole file, and the report lists them (`sr_cutoff_hz`,
`sr_ceiling_hz`). Changing either reruns AudioSR.

Measured with the real model on a 70-second excerpt of a recording that ends at 3 kHz: the loudest
two-second stretch of the generated octave went from 3.6 dB to 6.1 dB below the real octave under it,
the average stayed the same (-9.7 to -10.0 dB), and the quietest stretch was untouched. Not judged by ear.

## The pipeline

`src/vhs_concert_remaster/pipeline/orchestra_remaster.py`

1. **Pre-cleanup** (`stages/cleanup.py`) — zero-phase 30 Hz high-pass; **tonal restoration** for band-limited
   recordings (the long-term spectrum is compared with a reference orchestral balance and a smooth
   corrective EQ, by default 75% of the difference and at most +14 dB, is applied up to the recording's
   bandwidth: it brings back presence that is on the tape but buried, and invents nothing); mains hum detection on a
   median-over-time spectrum (finds 50 or 60 Hz within ±0.8 Hz of tape-speed error, then notches only
   the harmonics that actually stand out); hiss reduction with an attenuation limit. Dual-mono tapes
   are folded to mono first, which also averages down uncorrelated noise.
2. **Stem extraction** (`stages/separation.py`) — one pass of Mega 53 at 44.1 kHz. Stems are grouped
   per STFT bin by maximum magnitude (MSST's `max_fft`), because Mega 53 stems are hierarchical and
   summing `wind + woodwind + brass` would double shared content. Everything the stems do not claim
   becomes the residual: room ambience, instruments that were not chosen, audience noise, and nearly
   all of the deep bass. It is mixed at −6 dB by default, and its part below 180 Hz always at full
   level in the centre.
3. **Super-resolution** (`stages/superres.py`) — first the recording's real bandwidth is measured: the
   highest band whose level still moves with the music (steady tape hiss does not count). If that is
   16 kHz or more, the recording is already full-band and AudioSR is skipped entirely. Otherwise
   AudioSR runs per stem in 10.24 s chunks (two chunks per GPU batch) with crossfades. Each stem is
   regenerated from where that stem actually runs out, which after separation of a dull recording
   can be far below the recording's own bandwidth (a piano stem empty above 5.7 kHz in a recording
   that reaches 10 kHz); below that point the original is kept. The result is blended by the
   per-stem wet/dry amount.
4. **Stereo upmix** (`stages/upmix.py`) — `L = m + w·s`, `R = m − w·s` with `s` an all-pass-decorrelated,
   high-passed copy, so `L + R` is exactly `2m` (100% mono compatible at any width); constant-power
   stage panning; true-stereo convolution with a parametric concert hall (early reflections with
   adjustable width, three-band decaying tail) or your own 1/2/4-channel impulse response.
5. **Master** (`stages/master.py`) — stem gains, gentle bus compression (1.6:1), peak target and a
   safety limiter; 24-bit 48 kHz WAV and FLAC.

Long recordings: the neural stages run in overlapping chunks (`chunking.py`), so GPU memory does not
grow with duration. The filter and mix stages hold whole stems in RAM (about 0.7 GB per stereo hour
per stem at 48 kHz float32).

## What "restoration" can and cannot do here

For a poor recording the app now does three different things, in increasing order of invention:

1. **Cleaning** — hum, rumble, hiss. Removes; adds nothing.
2. **Tonal restoration** — re-balances a dull or boomy recording with EQ. Everything you hear was on the tape.
3. **Generation (AudioSR)** — a diffusion model writes new high frequencies where a stem has none. It is
   plausible, not recovered, and it only fills in above what exists; it does not re-play the notes.

Regenerating every instrument's part outright (new, clean audio of the same performance) is not something
any open model does faithfully today. The options that go further, none of them integrated yet:

| Approach | What it would do | Catch |
| --- | --- | --- |
| [SonicMaster](https://github.com/AMAAI-Lab/SonicMaster) (ICML 2026, Apache-2.0) | Passes the audio through a generative model that re-synthesises all of it, steered by a text instruction | Needs the Stable Audio VAE, which is gated: a Hugging Face account, acceptance of Stability's licence and an access token |
| [A2SB](https://github.com/NVIDIA/diffusion-audio-restoration) (NVIDIA) | Stronger music-specific bandwidth extension and inpainting than AudioSR | NVIDIA non-commercial licence; still only fills in what is missing |
| Piano re-performance ([Transkun](https://pypi.org/project/transkun/) transcription, then a sampled piano) | Truly new, clean piano audio playing the transcribed notes, timing and dynamics | It is a different instrument playing your notes: your touch, pedalling and the hall are replaced. No equivalent exists for an orchestra |

## Badly degraded recordings

Things learned from a 64 kbps mono MP3 of a concert (noisy, squeezed dynamics, nothing above 3 kHz):

- **Decoding.** Compressed formats (MP3, AAC, …) are decoded with ffmpeg. libsndfile's MP3 decoder
  silently returned 4.2 of 9.5 minutes of that file, with frames missing throughout, so everything
  downstream was working on a mangled copy. Only WAV / FLAC / AIFF go through libsndfile.
- **Noise.** There may be no noise-only moment to learn from: the quietest passages are still music.
  The noise floor is therefore estimated between the partials over the whole piece. Use a higher limit
  for a recording this noisy (`--denoise-db 22`); on that file it brought the measured noise-likeness
  from 0.28 to 0.20 while changing the music's level by 1 dB.
- **Bandwidth.** MP3 noise above the real content pulses with the music and fools a detector that only
  asks whether a band "moves with the performance". Two more checks find the true edge: a flat noise
  plateau, and a cliff (a drop of 11 dB or more within a third of an octave to 30 dB below the mid-range).
  That file reads 3.0 kHz instead of 10 kHz, so tonal restoration no longer boosts codec noise and
  AudioSR regenerates everything above 3 kHz.
- **Applause** is detected (it is noise-like inside narrow bands) and left out of the score alignment.
- **A score without the soloist.** If the MIDI has the orchestra but not the piano, the separator's piano
  stem is removed before aligning, and rests in the score are matched to the orchestra's silences, so the
  solo passages anchor the alignment instead of confusing it.
- **Separation is weak on such material**: much of the music stays in the residual. Keep the Residual
  fader fairly high (-10 dB or more) or the result thins out; the stage image then comes mostly from the
  piano and whatever the score could assign.

```sh
uv run concert-remaster "003 Rondo.mp3" --preset orchestra-seated --score "Beethoven III.mid" \
    --stems piano violins1 violins2 violas cellos basses flutes oboes clarinets bassoons horns trumpets timpani \
    --denoise-db 22 --residual-db -10
```

## Order of the steps

1. Filters: rumble high-pass and hum notches.
2. Tonal restoration (EQ), band-limited recordings only. A full-band recording keeps its own balance:
   re-equalising one towards a generic reference was tried and judged less natural by ear. `--tone on`
   forces it.
3. Hiss reduction, band-limited recordings only.
4. **AudioSR on the whole recording** (`--sr-order before`, the default), band-limited recordings only.
5. Separation into stems, optionally guided by the score.
6. Staging, hall, mix and master.

With `--sr-order after`, step 4 moves behind step 5 and runs once per stem, which gives each stem its
own AI-enhance amount in the mixer. Upscaling first is the default because the separator was trained on
full-band music, the hiss in the tape's empty upper band is replaced instead of being handed to the
residual (on the test clip the 8–12 kHz band ended 6 dB closer to the clean original), every stem's
highs come from one consistent generation, and it needs one AudioSR pass instead of one per stem
(75 s against 99 s on a 40 s clip). The amount is then global: `--sr-amount` (default 0.7); changing
it means separating again.

## Things worth knowing

- **A steady stereo image.** The widener adds a phase-scrambled copy of each stem with opposite sign in the two
  channels. At the level first used (0.85) a single frequency could land 22 dB to one side, so held notes
  with vibrato swung across the stage and the sound seemed to circle. The level is now 0.3 (5 dB at most,
  enforced by a test); width comes mainly from where the stems sit and from the hall. If the image still
  moves too much, lower Stage width, then the hall's wet level.
- **Naturalness.** The stems plus the residual add up exactly to the cleaned recording, so how processed
  the result sounds is mostly the Residual fader: at −24 dB it is clean but sterile and (before the bass
  was exempted) bass-light; that was the first default and it did not survive a listening test. Hiss
  reduction is likewise skipped for full-band recordings, where it only eats quiet passages (3.7 dB on
  the test recording). For the most natural result raise Residual towards 0 dB and reduce Stage width
  and the hall; with Residual 0 dB, width 0 and hall 0 the master is the cleaned recording itself.
- **DeepFilterNet 3 is a speech enhancer.** On instrumental music it classifies the music as noise:
  measured on two orchestral clips it removed 29–34 dB of the programme, so with a 14 dB limit the
  "denoised" result is just the music turned down 14 dB. The default `--denoiser auto` therefore
  probes the loudest passage first and uses DeepFilterNet only if it leaves the programme within 3 dB;
  otherwise it switches to spectral subtraction against the measured tape-noise floor, with the same
  attenuation limit. The report says which one ran. `--denoiser deepfilternet` forces it anyway.
- **AudioSR and GPU memory.** Two chunks are diffused at a time: on a 16 GB card that reserves 10.5 GB
  and is 1.7 times faster than one chunk (77 s of audio in 36 s at 50 steps). Four chunks need about
  17 GB; Windows then spills into shared system memory instead of failing, which is slower than one
  chunk, so the batch is reduced automatically when the card is short of free memory. Close other
  GPU-heavy apps for the fastest run.
- **AudioSR generates plausible high frequencies; it does not recover the original ones.** Keep the
  wet/dry moderate for natural timbre. It is also slow (a diffusion model run per 10 s chunk, per stem).
  Use `--no-superres` for a quick first pass, and lower `--sr-steps` to trade quality for speed.
- **Separation quality depends on the material.** Mega 53 is trained on real instruments; dense
  orchestral tutti will leak between stems, and anything it does not recognise lands in the residual.
  If a recording sounds thin, raise `--residual-db`.
- Custom impulse responses are energy-normalised, so `--hall-reverb` behaves the same for any IR.

## What has been verified

Measured on Windows 11, RTX 5070 Ti (16 GB), torch 2.11+cu128, Python 3.11:

- The full five-stage run from the CLI and from the web UI (video upload, progress, A/B, live mixer,
  solo/mute, render, ZIP), on a 40 s public-domain orchestral clip degraded to VHS quality (mono, 9 kHz
  bandwidth, 50.2 Hz hum with harmonics, rumble, hiss). End to end it took 136 s with AudioSR at 50 steps,
  about a third of which is model loading; AudioSR itself ran at roughly real time per stem (6 s per
  10 s chunk, 6.8 GB VRAM). A re-mix of stages 4-5 took 2 s.
- On that clip: hum found at 50.25 Hz and its four harmonics notched; hiss reduction raised the SNR
  against the clean reference from 18.2 to 22.9 dB while changing the programme level by 0.2 dB; the
  piano stem came out empty, correctly, because the piece has no piano.
- The desktop app: opened a finished result, played it through the sound card (output silenced for the
  test), switched A / B / live, sought, changed a fader and rendered; the live mix matches the offline mix to
  55 dB below the signal and renders a block in about 10 ms of its 85 ms budget.
- 20 unit tests cover the live engine against the offline mix, the desktop window, the filters, hum detection (50 and 60 Hz, and a no-hum case), mono compatibility of
  the widener, panning, the hall's decay time, custom impulse responses, band splicing, output formats
  and the mixer's gain / mute / residual handling.

Not verified:

- **How it sounds.** Every check above is a measurement; nobody has listened to the results. Judge the
  presets, AudioSR amounts and hall settings on your own tapes.
- Dragging a file onto the desktop window, and listening through it: its tests ran without a visible
  window and with the output silenced. (A full remaster started from the app did run: 118 s for the 40 s clip.)
- A real VHS transfer, a recording with an actual piano soloist, recordings longer than a minute, and
  `--stage2 per-stem` and `--vocals`. (`--hall-ir`, video input and the `solo-piano` preset each ran once from the CLI.)
- Apple Silicon and CPU-only machines.

## Tests

```sh
uv run pytest            # DSP and plumbing tests, no model downloads
```

## Licence

The code in this repository is released under the MIT licence (see `LICENSE`).

It downloads and runs third-party models that have their own terms, and none of them is included here:
MVSep Mega 53 (BS-Roformer, via `pymss`), AudioSR, and DeepFilterNet 3. Check each model's licence
before using the results commercially. The desktop app uses PySide6 (Qt for Python, LGPL).

Restoring a recording does not change who owns it: the rights in the original performance and
recording stay with their owners.
