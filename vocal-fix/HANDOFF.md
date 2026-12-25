# vocal_fix 인수인계

- 무반주 노래를 보정하고 반주(`--mr`)와 섞는 파이썬 스크립트. `vocal_fix.py`는 마지막 상태 그대로임.
- 원칙: AI 음성 합성 금지, 음정 보정을 지금보다 세게 하지 않기, 학습 자료는 CC BY 4.0만, 학습은 한 번만 하고 기존 방식을 못 이기면 넣지 않기.
- 숨소리 모델: 더 많이 찾았지만 잘못 지운 시간도 늘어서 안 넣음 (9.1초 → 20.3초).
- 목표음 모델: 음계는 이겼지만(79.6 → 92.2%) 실제 노래에서 져서 안 넣음 (vocadito 71.3 → 65.2%).
- 추정 원인: VocalSet이 거의 음계·아르페지오라서. 같은 자료로 재학습하지 말 것.
- 다시 하려면: 실제 노래에 음 정답이 붙은 CC BY 4.0 자료가 필요함. vocadito는 시험용으로 이미 한 번 씀.
- 톤·잡음·음량은 학습한 적 없음.

## experiment 폴더 (기록용, vocal_fix.py 실행에는 필요 없음)

- `prep.py` → `train.py` → `evalu.py tune` → `test.py`: 실행 순서. `common.py`는 공용
- `criteria.json` 합격 기준, `chosen.json` 고른 설정, `pitch_scores.json`·`breath_scores.json` 점수
- 다시 돌리려면 작업 폴더에 `code/`를 만들어 `.py`와 `vocal_fix.py`를 넣고, 음원은 `d/vs`, `d/an`, `d/vo`에 풀어야 함
- 음원, 학습한 모델 두 개, 숨소리 학습 코드는 이 폴더에 없음
