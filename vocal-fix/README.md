# vocal_fix

무반주 노래 녹음의 음정, 숨소리, 톤, 음량을 다듬고 반주(MR)와 섞는 파이썬 스크립트입니다. AI 음성 합성은 쓰지 않습니다.

## 설치

ffmpeg가 필요합니다.

```
pip install numpy scipy soundfile soxr praat-parselmouth
```

## 사용

```
python vocal_fix.py 보컬.mp4 결과.mp4
python vocal_fix.py 보컬.mp4 완성본.mp3 --mr 반주.mp3 --offset 14.2
```

| 옵션 | 뜻 |
|---|---|
| `--mr 파일` | 반주와 섞어 완성본을 만듭니다. 빼면 보컬만 보정합니다. |
| `--offset 초` | 보컬 녹음의 0초가 반주의 몇 초에 오는지. 보컬 녹음이 먼저 시작하면 음수. |
| `--key D` | 시작 키. `--mr`이 있으면 반주에서 추정하며, 직접 준 값이 우선합니다. |
| `--mod 154:E` | 전조. 시간은 **보컬 녹음 기준**입니다. (반주 기준 시간 - offset) |
| `--breath 0~1` | 숨소리 제거 정도. 기본 1. |
| `--set 이름=값` | 세부 설정. 예: `vocal_over=3.5`(보컬이 반주보다 큰 정도, dB), `mix_lufs=-14`(완성본 음량) |

영상으로 저장하면 영상 길이에 맞춰 잘리고, 반주 전체 길이의 소리는 같은 이름의 `.wav`로 남습니다.
노래할 때 킥(38~65 Hz)이 간주보다 2 dB 넘게 작으면 결과의 `warnings`에 표시됩니다.

키와 전조, 숨소리 위치는 추정값이라 틀릴 수 있습니다. 결과는 직접 들어보고 확인하세요.

## 숨소리 판별 모델 실험 (미포함)

작은 CNN+GRU(파라미터 73,457개)를 학습해 현재 규칙 방식 `breaths()`와 비교했습니다. 숨소리는 더 많이 찾았지만 잘못 지운 시간이 늘어 넣지 않았습니다. 이 스크립트에는 아래 자료나 학습한 모델이 들어 있지 않습니다.

실험에 쓴 자료:

- **VocalSet 1.2** - J. Wilkins, P. Seetharaman, A. Wahl, B. Pardo, "VocalSet: A Singing Voice Dataset", ISMIR 2018. https://zenodo.org/records/1442513
- **VocalSet-Breath** - Festus Ewakaa Kahunla. https://huggingface.co/datasets/Ewakaa/Vocalset-Breath

두 자료 모두 CC BY 4.0입니다. https://creativecommons.org/licenses/by/4.0/
변경 사항: 250개 클립만 골라 울림과 잡음을 더하고 고역을 줄였으며, `silent_breaths`와 불확실 항목은 학습과 채점에서 뺐습니다.

## 목표음 판별 모델 실험 (미포함)

어떤 음을 부르려던 것인지 맞히는 작은 CNN+GRU(파라미터 46,616개)를 한 번 학습해 현재 규칙 방식 `notes()`와 비교했습니다. 음계와 아르페지오에서는 앞섰지만 실제 노래에서는 뒤져 넣지 않았습니다. 이 스크립트에는 아래 자료나 학습한 모델이 들어 있지 않습니다.

| 시험 | 현재 `notes()` | 모델 |
|---|---|---|
| vocadito 40곡, 목표음 정확도 | 71.3% | 65.2% |
| vocadito 40곡, 1반음 넘게 빗나간 시간 | 9.7% | 14.7% |
| VocalSet 시험 가수 4명, 목표음 정확도 | 79.6% | 92.2% |

실험에 쓴 자료:

- **VocalSet 1.2** - 위와 같음
- **Annotated-VocalSet** - B. Faghih, J. Timoney, "Annotated-VocalSet: A Singing Voice Dataset", Applied Sciences 12(18):9257, 2022. https://zenodo.org/records/7061507
- **vocadito** (시험에만 사용) - R. M. Bittner 외, "vocadito: A Dataset of Solo Vocals with f0, Note, and Lyric Annotations", 2021. https://zenodo.org/records/5578807

세 자료 모두 CC BY 4.0입니다. https://creativecommons.org/licenses/by/4.0/
변경 사항: 말소리와 트릴 등 일부 창법, 음높이 표시가 맞지 않는 파일을 빼고, 추출한 음정값에 어긋남, 끊김, 빠르기 변화를 더했습니다.

## 면책

있는 그대로(AS IS) 제공합니다. 사용 결과에 대한 책임은 사용자에게 있습니다. 반주와 노래의 저작권은 사용자가 직접 확인하세요.
