<img src="https://raw.githubusercontent.com/sjw0328/archive/main/docs/vocal-fix.svg" width="100%" alt="vocal_fix. A cappella recording correction.">

[Korean](https://github.com/sjw0328/archive/blob/main/vocal-fix/README.ko.md)

A Python script that corrects pitch, breaths, tone and loudness in a cappella recordings and mixes them with a backing track. It does not use AI voice synthesis.

## Install

ffmpeg is required.

```
pip install numpy scipy soundfile soxr praat-parselmouth
```

## Use

```
python vocal_fix.py vocal.mp4 result.mp4
python vocal_fix.py vocal.mp4 final.mp3 --mr backing.mp3 --offset 14.2
```

<table>
<tr>
<th width="300" align="left">Option</th>
<th width="700" align="left">Meaning</th>
</tr>
<tr><td><code>--mr FILE</code></td><td>Mixes with a backing track into a finished song. Without it, only the vocal is corrected.</td></tr>
<tr><td><code>--offset SECONDS</code></td><td>Where second 0 of the vocal recording falls in the backing track. Negative if the vocal recording starts first.</td></tr>
<tr><td><code>--key D</code></td><td>Starting key. With <code>--mr</code> it is estimated from the backing track; a value you give takes priority.</td></tr>
<tr><td><code>--mod 154:E</code></td><td>Key change. The time is <b>relative to the vocal recording</b> (backing track time - offset).</td></tr>
<tr><td><code>--breath 0~1</code></td><td>How much breath noise to remove. Default 1.</td></tr>
<tr><td><code>--set NAME=VALUE</code></td><td>Detailed settings. For example <code>vocal_over=3.5</code> (how much louder the vocal is than the backing track, dB) or <code>mix_lufs=-14</code> (loudness of the finished song)</td></tr>
</table>

When saving as a video, the result is cut to the video length, and the audio for the full backing track is kept as a `.wav` with the same name.
If the kick (38 to 65 Hz) is more than 2 dB quieter while singing than in the interlude, it is reported in `warnings`.

Key, key changes and breath positions are estimates and can be wrong. Listen to the result and check it yourself.

<details>
<summary><b>Breath detection model experiment (not included)</b></summary>
<br>

A small CNN+GRU (73,457 parameters) was trained and compared with the current rule-based `breaths()`. It found more breaths, but it also removed more audio by mistake, so it was not added. The data below and the trained model are not included in this script.

Data used in the experiment:

- **VocalSet 1.2** - J. Wilkins, P. Seetharaman, A. Wahl, B. Pardo, "VocalSet: A Singing Voice Dataset", ISMIR 2018. https://zenodo.org/records/1442513
- **VocalSet-Breath** - Festus Ewakaa Kahunla. https://huggingface.co/datasets/Ewakaa/Vocalset-Breath

Both are CC BY 4.0. https://creativecommons.org/licenses/by/4.0/
Changes: only 250 clips were selected, reverb and noise were added and high frequencies reduced; `silent_breaths` and uncertain items were left out of training and scoring.

</details>

<details>
<summary><b>Target note model experiment (not included)</b></summary>
<br>

A small CNN+GRU (46,616 parameters) that guesses which note the singer meant was trained once and compared with the current rule-based `notes()`. It did better on scales and arpeggios but worse on real songs, so it was not added. The data below and the trained model are not included in this script.

<table>
<tr>
<th width="250" align="left">Test</th>
<th width="500" align="left">Current <code>notes()</code></th>
<th width="250" align="left">Model</th>
</tr>
<tr><td>vocadito, 40 songs, target note accuracy</td><td>71.3%</td><td>65.2%</td></tr>
<tr><td>vocadito, 40 songs, time off by more than 1 semitone</td><td>9.7%</td><td>14.7%</td></tr>
<tr><td>VocalSet, 4 test singers, target note accuracy</td><td>79.6%</td><td>92.2%</td></tr>
</table>

Data used in the experiment:

- **VocalSet 1.2** - same as above
- **Annotated-VocalSet** - B. Faghih, J. Timoney, "Annotated-VocalSet: A Singing Voice Dataset", Applied Sciences 12(18):9257, 2022. https://zenodo.org/records/7061507
- **vocadito** (testing only) - R. M. Bittner et al., "vocadito: A Dataset of Solo Vocals with f0, Note, and Lyric Annotations", 2021. https://zenodo.org/records/5578807

All three are CC BY 4.0. https://creativecommons.org/licenses/by/4.0/
Changes: speech, some techniques such as trills, and files with mismatched pitch labels were left out; offsets, dropouts and tempo changes were added to the extracted pitch values.

</details>

## Disclaimer

Provided "AS IS". You are responsible for the results of using it. Check the copyright of backing tracks and songs yourself.
