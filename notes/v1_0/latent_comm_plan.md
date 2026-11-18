# v1.0 설계: 토큰 없는 모델 간 잠재 소통

## 1. 질문

한 모델이 읽은 내용을, 텍스트를 생성하지 않고 내부 상태만으로 다른 모델에게 넘길 수 있는가?

v0.x는 이 질문을 "큰 모델의 중간 층을 작은 모델 층으로 교체"로 옮겼고, 그 결과 소통을 시험하지 못했다.
보내는 쪽에 고유 정보가 없었고, 천장이 "소통 없는 9B"였으며, 텍스트 소통과 비교하지 않았다.
v1.0은 이 세 가지를 뒤집는다.

| | v0.x | v1.0 |
|---|---|---|
| 보내는 쪽 | 2B의 중간 층 몇 개, 자기 입력 없음 | 지문을 끝까지 읽은 온전한 2B |
| 받는 쪽 | 층을 제거한 9B | 온전한 9B, 지문은 못 봄 |
| 비교 대상 | 층 생략, 브리지 | 텍스트 전달, 메시지 없음, 지문 직접 읽기 |
| 지표 | 9B 자기 출력과의 KL | 과제 정확도, 생성 토큰 수, 지연 |

## 2. 과제

지문이 있어야 풀 수 있고 정답이 토큰 하나인 객관식 독해를 쓴다.

- 데이터: RACE-middle (`ehovy/race`, config `middle`). 학습 약 2.5만 문항, 검증·시험 각 약 1.4천 문항(로드 시 확인).
- 정답이 한 토큰이어야 하는 이유: 받는 쪽 질문 위치의 상태는 다음 토큰 하나만 안정적으로 담는다. 여러 토큰 정답은 채널이 아니라 디코딩 한계를 재게 된다.
- 분할: 학습은 train, 층 선택·조기 종료는 validation 500문항, 최종 보고는 test 1,000문항. test는 최종 확인 전까지 건드리지 않는다.
- 표본 ID는 고정 시드로 뽑아 저장한다(`sample_indices` 재사용).

프롬프트는 고정한다.

```
지문 접두:  "Passage:\n{article}\n\n"
질문 부분:  "Question: {question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:"
```

- 보내는 쪽 입력 = BOS + 지문 접두 + 질문 부분
- 받는 쪽 입력 = BOS + 질문 부분
- 두 입력은 토큰 ID 수준에서 이어 붙여 만든다. 문자열로 합쳐 토크나이즈하면 경계 토큰이 달라져 위치 정렬이 깨진다.
- 512토큰을 넘는 문항은 버리고 개수를 기록한다.
- 채점은 다음 토큰 로짓을 " A"," B"," C"," D" 네 토큰으로 제한해 한다. 네 문자가 각각 단일 토큰인지 로드 시 assert한다.

## 3. 채널

메시지는 보내는 쪽 k층 출력 중 **질문 부분 위치**의 잔차 벡터들이다. 질문 부분은 양쪽 입력에 같은 토큰으로 들어 있으므로 위치가 1:1로 맞는다(Gemma는 RoPE라 절대 위치 차이는 문제되지 않는다).
받는 쪽은 j층 출력의 같은 위치에 메시지를 넣고 나머지 층을 그대로 실행한다. 층은 하나도 빼지 않는다.

- 받는 쪽이 추가로 처리하는 위치가 0개다. KV 캐시 전달도, 프리픽스 토큰도 없다.
- Phase 0(같은 모델): 그대로 **교체**한다. 학습 파라미터 없음.
- Phase 1(2B→9B): `h_j ← h_j + W·m + b`. `W`는 2304→3584 아핀 사상(약 826만 파라미터).

게이트는 쓰지 않는다. v0.x에서 tanh 스칼라 게이트(초기값 0.01)는 모든 변형에서 0.07 근처에 묶였다. 대신 `W`를 0 또는 릿지 해로 초기화한다. 0 초기화면 학습 시작 시 받는 쪽은 "메시지 없음"과 정확히 같다.

## 4. 단계와 통과 기준

### Phase 0. 학습 없는 이식 (2B → 2B)

목적은 두 가지다. 파이프라인(위치 정렬, 채점, 부트스트랩)을 검증하고, 지문 정보가 몇 층에서 질문 위치로 넘어오는지 곡선을 얻는다.

- 조건: 메시지 없음, 지문 직접 읽기, 질문 부분 전체 이식@k, 마지막 위치만 이식@k, 섞은 메시지 이식@k(다른 문항의 메시지)
- k는 전 층을 훑는다. 순전파만 하므로 싸다.
- 회복률 `R(k) = (정확도_이식 − 정확도_없음) / (정확도_직접 − 정확도_없음)`

통과 기준(dev에서 k 선택, test에서 보고):
- 마지막 3개 층이 아닌 어떤 k에서 `R ≥ 0.5`
- 섞은 메시지는 "메시지 없음"과 신뢰구간 안에서 같거나 낮을 것
- "메시지 없음"과 "지문 직접 읽기"의 정확도 차이가 15%p 이상일 것. 미달이면 데이터셋을 바꾼다.

실패하면 학습으로 넘어가지 않는다. 질문 위치 잔차가 지문을 담지 못한다는 뜻이므로 메시지 정의부터 바꿔야 한다.

### Phase 1. 크기가 다른 쌍 (2B가 읽고 9B가 답한다)

단계 A — 닫힌 형태 정렬(SGD 없음):
- 학습 문항 2,000개에서 `X` = 2B k층 질문 위치 상태, `Y` = 9B j층에서 (지문을 읽었을 때 상태 − 안 읽었을 때 상태)를 모은다.
- 릿지 회귀 `W = (XᵀX + λI)⁻¹XᵀY`. λ는 3개 값 중 dev NLL로 고른다.
- (k, j) 후보는 최대 4개다. k는 Phase 0 곡선의 `R=0.5` 지점과 `R=0.9` 지점, j는 12와 20. 릿지 단독 dev NLL로 1개를 고른다.

단계 C — 출력 학습:
- 릿지 해에서 시작해 `W, b`만 학습한다. 백본은 4비트 동결.
- 손실: 정답 문자 CE + 9B가 지문을 직접 읽었을 때의 4지 분포에 대한 KL. 교사 분포는 학습 전에 한 번 계산해 저장한다.
- 예산: 최대 1 epoch(약 3,000 스텝, micro-batch 1 × 누적 8), dev NLL이 멈추면 조기 종료.
- 학습률은 {1e-4, 3e-4, 1e-3} 스윕, 학습 시드 3개.

## 5. 비교 조건 (Phase 1)

| 조건 | 받는 쪽 9B가 받는 것 | 역할 |
|---|---|---|
| `floor` | 질문만 | 바닥 |
| `sender_alone` | (2B가 지문 읽고 직접 답) | 약한 쪽 혼자의 실력 |
| `text_answer` | 2B의 답 문자 1토큰을 힌트로 | 가장 싼 텍스트 소통 |
| `text_note` | 2B가 쓴 근거 한 문장(최대 48토큰) | 일반적인 텍스트 소통 |
| `latent_ridge` | 릿지 사상만 거친 메시지 | SGD 없는 잠재 소통 |
| `latent` | 학습한 사상을 거친 메시지 | 본 조건 |
| `latent_noctx` | 2B가 **지문 없이** 질문만 읽고 만든 메시지 | 어댑터 용량·과제 적응만의 효과 |
| `latent_shuffled` | 다른 문항의 메시지 | 내용 사용 여부 |
| `ceiling` | 지문 + 질문 | 천장 |

`latent_noctx`는 v0.x의 브리지에 해당하는 대조군이다. `latent`와 같은 초기화 절차, 같은 스텝 상한, 같은 학습률 스윕, 같은 조기 종료 규칙을 준다. v0.x에서 대조군만 예산이 적었던 문제를 반복하지 않는다.

## 6. 판정 기준 (사전 고정)

test 1,000문항, 문항 단위 쌍체 부트스트랩 95% 신뢰구간(`paired_bootstrap_delta` 재사용).

주 판정 — 셋 다 만족해야 "잠재 채널이 내용을 전달했다"고 쓴다.
1. `latent − floor > 0`, 구간이 0을 제외
2. `latent − latent_noctx > 0`, 구간이 0을 제외
3. `latent_shuffled ≤ floor` (구간 안)

부 판정 — 결과를 그대로 보고한다.
- `latent` 대 `sender_alone`: 강한 받는 쪽이 약한 쪽의 답을 그대로 옮기는 것 이상을 해내는가
- `latent` 대 `text_note`: 정확도 차이와 함께 생성 토큰 수, 문항당 실제 지연, 최대 VRAM

비용은 정직하게 적는다. 잠재 조건에서도 2B는 지문을 한 번 순전파한다. 줄어드는 것은 2B의 디코딩 스텝과 9B가 읽는 메모 길이다. 따라서 "즉각성" 이득은 `text_note` 대비로만 주장할 수 있고, 1토큰짜리 `text_answer` 대비로는 주장할 수 없다.

## 7. 코드 재사용

기존 코드로 되는 것:
- `load_backbones`: 4비트 동결 로딩. 로더가 `split:` 블록을 검사하므로 새 설정에도 유효한 `split:`을 남긴다.
- `GemmaCausalLMRunner`: `prepare_from_input_ids` → `run_layers(state, 0, j)` → `state.with_hidden(...)`로 주입 → `run_layers(state, j+1, 마지막)` → `logits_from_hidden`. 훅과 KV 캐시가 필요 없다.
- `EntryProjector(input_dim=2304, output_dim=3584, use_rmsnorm=False, rms_norm_eps=...)`: 차원이 일반화돼 있어 반대 방향으로 그대로 쓴다. 생성 직후 `linear` 가중치를 0 또는 릿지 해로 덮어쓴다.
- `build_stage_b_optimizer`, `save_checkpoint`, `load_checkpoint`, `seed_everything`, `export_run_metadata`
- `greedy_generate`: 텍스트 조건의 2B 생성
- `eval_speed.py`의 지연·VRAM 측정 방식
- `assert_frozen`, `count_parameters`: 테스트

새로 쓰는 것:
- `src/v1_0/comm_data.py`: RACE를 (보내는 쪽 ID, 받는 쪽 ID, 질문 위치 구간, 정답)으로 변환
- `src/v1_0/comm_channel.py`: 메시지 추출, 주입 후 로짓 계산, 조건별 분기
- `src/v1_0/run_comm.py`: CLI 모드 `phase0`, `ridge`, `train`, `eval`
- `configs/v1_0/debug_tiny_comm.yaml`, `configs/v1_0/gemma2_comm.yaml`
- `tests/test_v10_comm.py`: 양쪽 질문 구간의 토큰 ID 일치, 메시지가 0이면 로짓이 `floor`와 동일, 백본 동결, 섞은 메시지는 로짓이 달라짐

## 8. AGENTS.md와 어긋나는 점

구현 전에 `AGENTS.md`에 v1.0 절을 추가해야 한다. 현재 문서는 층 교체를 "올바른 프레이밍"으로 못박고 있다.

- 목표: 중간 블록 교체 → 정보 격차가 있는 두 모델 사이의 잠재 메시지 전달
- 필수 기준선: skip-only, bridge-only → 5절의 조건들
- 3단계(A/B/C): A는 닫힌 형태 정렬, B는 없음, C는 출력 학습
- 게이트: 0 근처 초기화 스칼라 게이트 → 0 또는 릿지 초기화 사상

그대로 지키는 것: 단일 GPU, 동결 4비트 백본, Gemma-2 동일 계열, 인터페이스만 학습, greedy 디코딩, YAML 설정, 고정 시드와 저장된 ID, KV 캐시 인프라 없음, 다중 에이전트 오케스트레이션 없음, "생각 전달" 과장 금지. 9B가 최종 로짓을 소유한다는 원칙도 유지된다.

## 9. 모르는 것

- 질문 위치 잔차가 지문 정보를 충분히 담는지. Phase 0이 학습 없이 답한다.
- 9B가 잠재 메시지로 2B 혼자보다 잘할 수 있는지. 부 판정으로만 둔다.
- RACE의 질문만 읽었을 때 정확도가 얼마나 높은지. 높으면 바닥과 천장의 간격이 줄어든다.
- 5090에서의 처리량. 측정한 적이 없다.

Phase 1이 통과하기 전에는 다음을 하지 않는다: 질문을 모르는 보내는 쪽(지문만 읽고 압축), 9B→2B 방향, 다른 계열 모델 쌍, KV 캐시 전달.

## 10. Phase 0 실행

```
# 디버그 스모크 (가중치 불필요, CPU)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase0 --split dev --output-dir outputs/v1_0_smoke/phase0_dev
# dev 500문항, 전 층 스윕 및 층 선택
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm.yaml --mode phase0 --split dev --output-dir outputs/v1_0/phase0_dev --report-path notes/v1_0/phase0_dev_report.md
# test 1,000문항 확인: dev에서 고른 층 K를 명시한다(--layers 없으면 오류)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm.yaml --mode phase0 --split test --layers K --output-dir outputs/v1_0/phase0_test --report-path notes/v1_0/phase0_test_report.md
```

## 11. Phase 1a 실행 (릿지 채널)

SGD 출력 학습("단계 C")은 릿지 단독 결과와 실측 처리량을 확인할 때까지 미룬다.

```
# 릿지 적합 (train 2,000문항, (arm, k, j, λ) 전 조합 → ridge.pt)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm.yaml --mode ridge --output-dir outputs/v1_0/phase1_ridge
# dev 선택 (arm별 dev NLL 최소 → selection.json, 중단 시 같은 명령으로 재개)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm.yaml --mode phase1 --split dev --ridge-path outputs/v1_0/phase1_ridge/ridge.pt --output-dir outputs/v1_0/phase1_dev --report-path notes/v1_0/phase1_dev_report.md
# test 확인 (--selection 없으면 오류)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm.yaml --mode phase1 --split test --selection outputs/v1_0/phase1_dev/selection.json --output-dir outputs/v1_0/phase1_test --report-path notes/v1_0/phase1_test_report.md
# 9B Phase 0 진단 (받는 쪽 층 곡선, 일부 층·문항만)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_large.yaml --mode phase0 --split dev --layers 8 12 16 20 24 28 --max-examples 100 --output-dir outputs/v1_0/phase0_large_dev
```

## 12. Phase 1b 설계 (과제 손실 미세조정)

2026-11-15, Phase 1b 결과를 보기 전에 고정한다.

Phase 1a test 결과는 잠재 메시지 0.653, 2B 혼자 0.615, 9B 자기 상태 이식 0.847이다. Phase 1b는 남은 간격 0.194가 사상 탓인지 2B 상태 탓인지 가른다.

설계:

- **학습 대상**: 선형 사상 W, b뿐이다(2304 → 3584, 약 826만 개). 초기값은 dev에서 고른 릿지 해다(`outputs/v1_0/phase1_dev/selection.json`의 ctx와 noctx). 백본은 동결한다.
- **손실**: 9B 마지막 위치에서 A~D 네 선택지에 대한 정답 NLL이다. 평가 지표와 같다. 기울기는 9B 21~41층을 거쳐 주입한 delta로만 흐른다.
- **예산이 같은 대조군**: 지문을 안 읽은 2B 상태로 만드는 사상(noctx)을 같은 문항, 같은 순서, 같은 스텝, 같은 학습률로 함께 학습한다. 질문만으로 얻을 수 있는 이득(답 분포 보정 등)은 이 대조군이 가져간다.
- **데이터**: train 6,000문항을 한 번만 통과한다. 릿지에 쓴 2,000문항이 앞부분이다. 문항을 한 번씩만 보므로 암기할 여지가 없다.
- **최적화**: Adam, 학습률 후보 1e-5와 1e-4, 16문항 누적, 스케줄과 감쇠 없음.
- **선택**: 0문항 시점(릿지 해)과 1,000문항마다 dev 500문항을 평가한다. arm별로 dev NLL이 가장 낮은 (학습률, 시점)을 고른다. test는 고른 사상으로 한 번만 돌린다.
- **test**: Phase 1a와 같은 1,000문항, 같은 비교 조건 전부에 더해 1a 릿지 사상과 쌍체 비교한다.

판정 기준 (test 정확도, 쌍체 부트스트랩 95% 구간):

1. **지문 고유 전달**: 미세조정 잠재 − 미세조정 대조(noctx)의 하한 > 0.
2. **학습 효과**: 미세조정 잠재 − 1a 릿지 잠재의 하한 > 0.
3. **간격 해석**: 남은 간격 G = (9B 자기 상태 이식) − (미세조정 잠재). 1a의 G는 0.194다.
   - G ≤ 0.097 (절반 이상 닫힘): 한계는 사상이었다.
   - G ≥ 0.146 (4분의 1도 못 닫힘): 한계는 2B 상태이거나 선형이라는 형태다.
   - 그 사이: 혼합.
4. **보고만 하는 것**: 2B 혼자 대비, 근거 문장 대비, 섞은 메시지.

하지 않는 것: 비선형 사상, 여러 층 주입, 교사 증류 손실, 학습 중단 후 재개.

## 13. Phase 1b 실행

§12 설계 그대로다. 두 arm × 두 학습률(4개 변형)을 train 6,000문항 한 번 통과로 함께 학습하고, 0문항 시점과 1,000문항마다 dev로 평가해 arm별로 고른다. 학습은 중단 후 재개하지 않는다(중단되면 처음부터 다시 돈다).

```
# 디버그 스모크 (가중치 불필요, CPU; --max-examples는 train과 dev를 모두 자른다)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1b --selection outputs/v1_0_smoke/p1b/dev/selection.json --output-dir outputs/v1_0_smoke/p1b/phase1b
# 학습 + dev 선택 (초기값은 Phase 1a dev 선택 → maps.pt, selection.json, history.csv)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm.yaml --mode phase1b --selection outputs/v1_0/phase1_dev/selection.json --output-dir outputs/v1_0/phase1b --report-path notes/v1_0/phase1b_dev_report.md
# test 확인 (고른 사상으로 한 번만; 1a 릿지 잠재와 쌍체 비교: latent_ridge_minus_reference_latent_ridge)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm.yaml --mode phase1 --split test --selection outputs/v1_0/phase1b/selection.json --reference-rows outputs/v1_0/phase1_test/rows.jsonl --output-dir outputs/v1_0/phase1b_test --report-path notes/v1_0/phase1b_test_report.md
```

test 결과의 `latent_ridge`와 `latent_ridge_noctx`는 이 실행에서 미세조정한 사상이다(보고서 머리의 사상 파일과 키로 확인한다). §12 판정 1은 `latent_ridge_minus_latent_ridge_noctx`, 판정 2는 `latent_ridge_minus_reference_latent_ridge`다.

## 14. Phase 1 결과 (2026-11-15)

RACE-middle test 1,000문항. 2B가 지문을 읽고 9B는 질문만 본다. 보고서는 `phase1_test_report.md`(1a), `phase1b_dev_report.md`, `phase1b_test_report.md`(1b)다.

| 조건 | 1a 릿지 | 1b 미세조정 |
|---|---|---|
| 메시지 없음 | 0.507 | 0.507 |
| 잠재 메시지 | 0.653 | 0.745 |
| 대조: 지문을 안 읽은 2B의 메시지 | 0.525 | 0.584 |
| 다른 문항의 메시지 | 0.477 | 0.447 |
| 2B 혼자 | 0.615 | 0.615 |
| 2B의 답 한 글자 (텍스트) | 0.572 | 0.572 |
| 2B의 근거 문장 (텍스트, 300문항) | 0.630 | 0.630 |
| 9B 자기 상태 이식 | 0.847 | 0.847 |
| 9B가 지문 직접 읽기 | 0.858 | 0.858 |

§12 판정 (쌍체 부트스트랩 95% 구간):

1. 지문 고유 전달: 통과. 미세조정 잠재 − 미세조정 대조 = +0.161 [+0.128, +0.193].
2. 학습 효과: 통과. 미세조정 잠재 − 1a 릿지 잠재 = +0.092 [+0.063, +0.119].
3. 간격 해석: 혼합. G = 0.102 [0.077, 0.128]로 0.097과 0.146 사이다.

사후 분석 (사전 등록하지 않음):

- 대조군도 학습으로 올랐다. 미세조정 대조 − 메시지 없음 = +0.077 [+0.046, +0.110], 미세조정 대조 − 1a 릿지 대조 = +0.059 [+0.026, +0.094]. 지문 없이도 얻는 과제 적응 이득이다.
- 지문 고유 전달분(잠재 − 대조)은 0.128에서 0.161로 늘었다. 그 증가분은 +0.033 [−0.003, +0.066]으로 0과 구분되지 않는다.
- 따라서 미세조정 잠재를 학습하지 않은 조건(메시지 없음, 2B 혼자, 텍스트, 9B 자기 상태 이식)과 비교한 차이에는 과제 적응이 섞여 있다. 깨끗한 비교는 대조군과의 차이뿐이고, 판정 3의 G도 그만큼 낙관적이다.
- 학습은 수렴하지 않았다. 두 arm 모두 마지막 시점(6,000문항, 학습률 1e-4)이 선택됐고 dev NLL이 끝까지 내려갔다.
- 기준 조건(메시지 없음, 2B 혼자, 텍스트 답, 9B 자기 상태 이식, 지문 직접 읽기)은 두 test 실행에서 문항 단위로 일치했다.

## 15. Phase 1b 연장 설계

2026-11-15, 연장 결과를 보기 전에 고정한다.

§14에서 학습이 수렴하지 않았고, 지문 고유 전달분의 증가(+0.033)는 0과 구분되지 않았다. 연장 실행은 학습을 더 하면 지문 고유 전달분이 자라는지 멈추는지 본다.

바꾸는 것 (`configs/v1_0/gemma2_comm_ext.yaml`):

- train 6,000 → 20,000문항. 같은 순열이라 앞의 6,000문항은 §12 실행과 같다.
- 학습률 후보 {1e-5, 1e-4} → {1e-4, 3e-4}. 첫 실행에서 후보의 위쪽 끝인 1e-4가 뽑혔기 때문이다.
- dev 평가 간격 1,000 → 2,000문항.

그 밖은 §12와 같다. 대조군(noctx)을 같은 문항, 같은 순서, 같은 학습률로 함께 학습하고, arm별로 dev NLL이 가장 낮은 시점을 골라 test를 한 번 돌린다.

D = (잠재 − 같은 실행의 대조군)의 test 정확도 차이로 둔다. 1a의 D는 0.128, 1b의 D는 0.161이다.

판정 기준 (쌍체 부트스트랩 95% 구간):

1. **성장**: D_연장 − D_1a의 하한 > 0이면 과제 학습이 지문 고유 전달을 늘린다.
2. **정체**: D_연장 − D_1b의 구간이 0을 포함하고 D_연장 < 0.20이면, 선형 사상으로 옮기는 지문 고유 전달은 6,000문항 이후 늘지 않는다.
3. **수렴 여부**: 선택된 시점이 다시 마지막 시점이면 수렴하지 않은 것으로 적는다.
4. **보고만 하는 것**: 9B 자기 상태 이식과의 간격, 대조군 − 메시지 없음(과제 적응), 2B 혼자 대비, 근거 문장 대비.

주의: 같은 test 1,000문항을 세 번째로 쓴다.

## 16. Phase 1b 연장 결과 (2026-11-15)

보고서는 `phase1b_ext_dev_report.md`, `phase1b_ext_test_report.md`(1b 기준 비교), `phase1b_ext_test_vs1a_report.md`(1a 기준 비교)다. test는 한 번 돌렸고, 1a 기준 요약은 같은 `rows.jsonl`에서 다시 계산했다. 학습은 다른 작업과 GPU를 나눠 쓰며 2시간 9분 걸렸다.

dev 선택: 두 arm 모두 학습률 1e-4, 20,000문항(마지막 시점). 6,000문항 시점의 dev 값은 §14 실행과 같았다(잠재 0.738 / NLL 0.6685). 학습률 3e-4는 모든 시점에서 1e-4보다 나빴다.

| 조건 (test 1,000문항) | 1a 릿지 | 1b 6,000문항 | 연장 20,000문항 |
|---|---|---|---|
| 잠재 메시지 | 0.653 | 0.745 | 0.772 |
| 대조: 지문을 안 읽은 2B의 메시지 | 0.525 | 0.584 | 0.596 |
| 다른 문항의 메시지 | 0.477 | 0.447 | 0.399 |
| D = 잠재 − 대조 | 0.128 | 0.161 | 0.176 [0.142, 0.209] |

학습하지 않는 조건(메시지 없음 0.507, 2B 혼자 0.615, 텍스트 답 0.572, 9B 자기 상태 이식 0.847, 지문 직접 읽기 0.858)은 세 test 실행에서 문항 단위로 일치했다.

§15 판정:

1. 성장: 충족. D_연장 − D_1a = +0.048 [+0.011, +0.081].
2. 정체: 기준 충족. D_연장 − D_1b = +0.015 [−0.016, +0.047]이고 D_연장 = 0.176 < 0.20.
3. 수렴 여부: 수렴하지 않았다. 마지막 시점이 다시 선택됐고 잠재 arm의 dev NLL이 끝까지 내려갔다(0.6685 → 0.5889).
4. 보고만 하는 것: 9B 자기 상태 이식 − 잠재 = +0.075 [+0.049, +0.103]. 대조 − 메시지 없음 = +0.089 [+0.055, +0.120]. 잠재 − 2B 혼자 = +0.157 [+0.125, +0.190]. 잠재 − 근거 문장(300문항) = +0.110 [+0.050, +0.173]. 지문 직접 읽기 − 잠재 = +0.086 [+0.061, +0.114].

사후 분석 (사전 등록하지 않음):

- 판정 2는 "늘지 않는다"보다 약하게 읽어야 한다. 구간 상한이 +0.047이라 6,000문항 이후의 증가가 0.05 이하라는 것까지만 말할 수 있다.
- NLL로 보면 경계선이다. (잠재 − 대조)의 NLL 차이는 1b보다 −0.036 [−0.073, −0.000] 더 벌어졌다. 정확도가 사전 등록한 지표이므로 판정은 바꾸지 않는다.
- 6,000문항 이후 대조군은 멈췄고 잠재만 올랐다. 잠재 단독: 정확도 +0.027 [+0.004, +0.051], NLL −0.050 [−0.082, −0.017]. 대조 단독: 정확도 +0.012 [−0.014, +0.038], NLL −0.014 [−0.046, +0.018]. 지문 없이 얻는 과제 적응은 메시지 없음 대비 약 +0.09에서 포화한 것으로 보인다.
- 다른 문항의 메시지는 학습할수록 더 해롭다(0.477 → 0.447 → 0.399, 연장에서 메시지 없음 대비 −0.108 [−0.147, −0.070]). 수신 모델이 메시지 내용에 더 의존하게 됐다는 뜻이고, 내용 전달이라는 해석과 맞는다.
- 수익은 줄어든다. D는 6,000문항에서 +0.033, 이후 14,000문항에서 +0.015 늘었다.

읽는 법: 선형 사상 하나로 옮기는 지문 고유 전달은 정확도 0.18 근처다. 9B 자기 상태 이식이 메시지 없음 대비 얻는 0.340의 절반쯤이다. 학습을 3배 넘게 늘려도 이 값은 0.05 넘게 움직이지 않았으므로, 남은 간격을 줄이려면 학습량보다 채널 형태(비선형 사상, 여러 층·위치 주입, 송신 층 선택)를 바꾸는 쪽이 맞다.

## 17. Phase 1c 설계 (채널 형태)

2026-11-15, Phase 1c 결과를 보기 전에 고정한다.

지금 채널은 "2B 10층의 질문 위치 상태 → 선형 사상 하나 → 9B 20층의 같은 위치"다. 지문 고유 전달 D(잠재 − 같은 예산의 대조군)는 0.18 근처에서 학습량에 반응하지 않았다(§16). Phase 1c는 이 좁은 채널(질문 위치만 쓰는 채널)의 한계가 어디에 있는지 가른다.

- (가) 사상의 형태: 선형이라 2B 상태를 9B 형식으로 옮기지 못한다.
- (나) 송신 층: 10층 하나에는 내용이 다 없다.
- (다) 2B가 질문 위치에 모아 둔 내용 자체: 어느 층을 어떻게 읽어도 부족하다.

Phase 0에서 확인한 것: 2B에서 지문 정보는 10~12층에 질문 위치로 넘어오고(자기 이식 회복률 test 0.87~0.96), 답은 16~17층에 마지막 위치에서 만들어진다. 9B에서는 12~20층 사이에 넘어온다. 송신 층은 지금까지 8과 10만 시험했다.

형태 (세 형태를 같은 문항, 같은 순서로 한 번에 학습한다):

| 형태 | 2B에서 읽는 것 | 사상 | 시험하는 것 |
|---|---|---|---|
| 기준 | 10층 | 선형 (§15와 같음) | 재현 |
| 여러 층 입력 | 10·16·22층을 이어 붙임 | 선형 (6912 → 3584) | (나) |
| 비선형 | 10층 | 선형 + 잔차 MLP | (가) |

- 여러 층 입력: 10층 블록은 릿지 해, 16·22층 블록은 0으로 시작한다.
- 비선형: `delta = x·W + b + W2·GELU(W1·x̂)`. `x̂`는 위치별 RMS로 나눈 입력(학습 파라미터 없음), 은닉 폭 2304, `W2`는 0으로 시작한다.
- 따라서 세 형태 모두 0문항 시점에는 릿지 해와 같은 출력을 낸다.
- 형태마다 같은 형태, 같은 예산의 대조군(지문을 안 읽은 2B 상태)을 함께 학습한다. 변형은 6개다.
- 초기값은 두 arm 모두 송신 10층 릿지 해로 통일한다: `ctx@10,20,0.001`, `noctx@10,20,0.1`. §12·§15의 대조군은 8층이었다(dev NLL 1.108 대 1.111).
- 그 밖은 §15와 같다: 수신 20층 주입, train 20,000문항 한 번 통과, Adam, 16문항 누적, dev 500문항을 2,000문항마다 평가, 변형별로 dev NLL이 가장 낮은 시점 선택. 학습률은 1e-4 하나다(두 번의 스윕에서 모두 뽑혔다).

확인 문항:

- **새 문항(판정용)**: validation에서 dev 500문항을 뽑은 순열의 나머지다. 936문항 중 길이 제한을 통과한 것 전부를 쓴다. 선택에도 보고에도 쓴 적이 없다.
- 새 문항의 한계: 936문항 중 668문항은 dev 문항과 지문을 공유한다. dev는 시점 선택에만 쓰므로 영향은 작다고 보지만 적어 둔다.
- 기존 test 1,000문항: 이전 표와 이어 보기 위한 참고용이다. 네 번째 사용이며 판정에 쓰지 않는다.

판정 기준 (새 문항, 정확도, 문항 단위 쌍체 부트스트랩 95% 구간). D_X = 형태 X의 (잠재 − 대조).

1. **재현**: D_기준의 하한 > 0. 지금까지의 결과가 새 문항에서도 성립하는지 본다.
2. **형태 효과**: D_여러층 − D_기준의 하한 > 0이면 (나)를, D_비선형 − D_기준의 하한 > 0이면 (가)를 지지한다. 형태별로 따로 판정한다.
3. **다음 단계** (판정 2 결과로 정한다):
   - 어느 형태든 통과하고 증가가 0.05 이상: 좁은 채널에 여지가 있다. 그 축을 더 민다(두 형태 결합 등).
   - 통과했지만 0.05 미만: 혼합. 나은 형태를 유지하고 Phase 1d로 간다.
   - 둘 다 실패: (다)다. 넓은 채널(Phase 1d)로 간다.
4. **수렴 여부**: 선택된 시점이 마지막 시점이면 수렴하지 않은 것으로 적는다.
5. **보고만 하는 것**: 형태별 잠재 − 메시지 없음, 형태별 대조 − 메시지 없음(과제 적응), 9B 자기 상태 이식과의 간격, 2B 혼자 대비, 근거 문장 대비, 다른 문항의 메시지, 기준 형태의 dev 곡선이 §16 실행과 얼마나 같은지.

해석할 때 주의:

- 형태 간 비교는 잠재끼리가 아니라 D끼리 한다. 파라미터가 많은 형태는 지문 없이도 과제 적응을 더 한다.
- 여러 층 입력에서 16·22층의 마지막 위치 상태에는 2B가 낸 답(정확도 0.62)이 들어 있다. D가 늘어도 "지문 내용이 더 넘어갔다"와 "2B의 결론이 넘어갔다"를 이 실험만으로는 구분하지 못한다.
- 여러 층 입력은 깊은 층의 상태 크기가 커서 같은 학습률에서 불안정할 수 있다. 본 실행 전에 실모델 200문항 스모크로 손실이 발산하지 않는지 확인하고, 설정을 바꾸게 되면 결과를 보기 전에 여기에 적는다.
- 단일 시드다.

하지 않는 것:

- 여러 수신 층 주입. 9B 자기 상태 이식이 20층 한 곳으로 천장에 닿으므로(0.847 대 0.858) 주입 지점은 부족하지 않다.
- 같은 예산으로 학습한 텍스트 기준선, 학습률 스윕, 시드 반복.
- 지문 위치 전달(Phase 1d).

Phase 1d 방향 (조건부, 세부는 1c 결과를 본 뒤 따로 고정한다): 메시지를 2B의 **지문 위치** 상태까지 넓힌다. 9B는 지문 자리에 내용 없는 채움 토큰을 두고, 그 위치에 사상한 상태를 받는다. 질문 위치로 정보를 가져오는 일을 2B가 아니라 9B가 하게 된다. 9B가 지문 길이만큼의 위치를 처리하므로 "받는 쪽 추가 위치 0개"라는 §3의 성질과 즉각성 주장은 약해진다.

비용 추정: 학습 2~3시간(변형 6개, GPU를 나눠 쓰는 조건), 확인 두 번에 약 40분.

### 스모크 뒤 수정 (2026-11-16, 본 실행 전에 고정)

실모델 200문항 스모크에서 여러 층 입력이 불안정했다. 50문항 만에 train NLL이 잠재 1.18, 대조 1.91까지 올랐고, 200문항 뒤 dev NLL은 잠재 0.929(시작 0.831), 대조 1.388(정확도 0.255)이었다. 기준과 비선형은 정상이었다(0.831 → 0.772, 0.774).

원인: 2B 질문 위치 상태의 위치별 RMS가 10층 2.6, 16층 4.5, 22층 9.0이다(dev 8문항 측정). 이어 붙인 입력의 L1 크기가 10층 하나의 약 6배라서, 같은 학습률에서 Adam 한 걸음이 delta를 약 6배 크게 움직인다. 기준 형태도 학습률을 3배(3e-4)로 올리면 나빠졌다(§16).

수정 (여러 층 입력에만 적용한다):

- 16·22층 블록을 위치별로 10층 상태와 같은 RMS가 되도록 크기만 맞춘다. 학습 파라미터는 없다.
- 학습률을 층 수로 나눈다(1e-4 / 3). 세 블록의 걸음 합이 기준 형태의 한 걸음과 같아진다.
- 0문항 시점의 출력은 그대로 릿지 해와 같다.

위험: 10층 블록은 기준 형태보다 3배 느리게 움직인다. 여러 층 입력이 기준보다 낮게 나오면 dev 곡선으로 학습률 탓인지 먼저 확인한다.

수정 뒤 200문항 스모크를 다시 돌려 확인한다. 스모크는 train과 dev의 앞 200문항만 쓴다. 새 문항과 test는 쓰지 않았다.

## 18. Phase 1c 실행

§17 설계 그대로다. 설정은 `configs/v1_0/gemma2_comm_1c.yaml`(`comm.phase1c`, `comm.fresh`)이다. 형태 3개 × arm 2개 = 변형 6개를 수신 모델 배치 패스 한 번으로 함께 학습한다. 출력은 `maps.pt`(선택된 사상 6개), `history.csv`(form 열), 형태별 `selection_<형태>.json`이다. 확인은 기존 `--mode phase1` 경로를 형태별로 한 번씩 돌린다. 기준(linear) 실행의 `rows.jsonl`을 `--reference-rows`로 주면 `latent_minus_noctx_minus_reference`가 D_형태 − D_기준이다(§17 판정 2). 판정 1(D_기준)은 기준 실행의 `latent_ridge_minus_latent_ridge_noctx`다. 여러 층 입력의 16·22층 블록은 위치별로 10층 RMS에 맞춰지고 학습률은 형태 spec의 `learning_rate`(3.333e-5)를 쓴다(§17 "스모크 뒤 수정").

학습은 dev 평가마다 `checkpoint.pt`(변형별 파라미터·Adam 상태·history·최선 시점)를 남긴다. 중단되면 **같은 명령을 다시 실행**하면 마지막 평가 지점부터 이어 간다. 설정·초기값·문항이 다른 체크포인트가 있으면 덮어쓰지 않고 멈추므로, 설정을 바꿨으면 새 `--output-dir`을 쓴다. 평가 로그 줄과 `results.json`의 `vram`에 최대 VRAM과 장치 여유 메모리(GB)가 남는다.

새 문항(`--split fresh`)은 dev와 같은 순열(validation, 시드 1101)에서 dev 500문항(길이 제한 통과분) 다음부터 길이 제한을 통과한 나머지 전부다.

```
# 디버그 스모크 (가중치 불필요, CPU)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode ridge --output-dir outputs/v1_0_smoke/p1c/ridge
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1c --ridge-path outputs/v1_0_smoke/p1c/ridge/ridge.pt --output-dir outputs/v1_0_smoke/p1c/phase1c --report-path outputs/v1_0_smoke/p1c/phase1c_dev_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1 --split fresh --selection outputs/v1_0_smoke/p1c/phase1c/selection_linear.json --output-dir outputs/v1_0_smoke/p1c/fresh_linear
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1 --split fresh --selection outputs/v1_0_smoke/p1c/phase1c/selection_mlp.json --reference-rows outputs/v1_0_smoke/p1c/fresh_linear/rows.jsonl --output-dir outputs/v1_0_smoke/p1c/fresh_mlp --report-path outputs/v1_0_smoke/p1c/fresh_mlp_report.md

# 실모델 200문항 스모크 (train과 dev를 모두 200문항으로 자른다; 로그의 train NLL로 발산 여부를 본다, §17 주의)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1c.yaml --mode phase1c --ridge-path outputs/v1_0/phase1_ridge/ridge.pt --max-examples 200 --output-dir outputs/v1_0/phase1c_smoke

# 본 학습 + dev 선택
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1c.yaml --mode phase1c --ridge-path outputs/v1_0/phase1_ridge/ridge.pt --output-dir outputs/v1_0/phase1c --report-path notes/v1_0/phase1c_dev_report.md

# 새 문항 확인 (판정용): 기준 먼저, 그다음 두 형태를 기준과 비교
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1c.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1c/selection_linear.json --output-dir outputs/v1_0/phase1c_fresh_linear --report-path notes/v1_0/phase1c_fresh_linear_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1c.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1c/selection_multi_layer.json --reference-rows outputs/v1_0/phase1c_fresh_linear/rows.jsonl --output-dir outputs/v1_0/phase1c_fresh_multi_layer --report-path notes/v1_0/phase1c_fresh_multi_layer_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1c.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1c/selection_mlp.json --reference-rows outputs/v1_0/phase1c_fresh_linear/rows.jsonl --output-dir outputs/v1_0/phase1c_fresh_mlp --report-path notes/v1_0/phase1c_fresh_mlp_report.md

# 기존 test 1,000문항 (참고용, 판정에 쓰지 않는다)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1c.yaml --mode phase1 --split test --selection outputs/v1_0/phase1c/selection_linear.json --output-dir outputs/v1_0/phase1c_test_linear --report-path notes/v1_0/phase1c_test_linear_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1c.yaml --mode phase1 --split test --selection outputs/v1_0/phase1c/selection_multi_layer.json --reference-rows outputs/v1_0/phase1c_test_linear/rows.jsonl --output-dir outputs/v1_0/phase1c_test_multi_layer --report-path notes/v1_0/phase1c_test_multi_layer_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1c.yaml --mode phase1 --split test --selection outputs/v1_0/phase1c/selection_mlp.json --reference-rows outputs/v1_0/phase1c_test_linear/rows.jsonl --output-dir outputs/v1_0/phase1c_test_mlp --report-path notes/v1_0/phase1c_test_mlp_report.md
```

구현에서 정한 것: 비선형 형태의 RMS 정규화는 분모에 1e-6을 더한다. GELU는 정확한(erf) 형태다. `W1`은 `nn.Linear(2304, 2304, bias=False)` 기본 초기화를 `training.seed`로 고정해 만들며 두 arm이 같은 값에서 시작한다.

## 19. Phase 1c 결과 (2026-11-16)

보고서는 `phase1c_dev_report.md`, `phase1c_fresh_{linear,multi_layer,mlp}_report.md`(판정용), `phase1c_test_{linear,multi_layer,mlp}_report.md`(참고용)다. 학습은 76분, 확인은 형태 3개씩 두 묶음을 동시에 돌려 71분 걸렸다. 새 문항은 길이 제한을 통과한 922문항이다.

dev 선택 (변형별 dev NLL 최저 시점):

| 형태 | 잠재: 시점, dev NLL, 정확도 | 대조: 시점, dev NLL, 정확도 |
|---|---|---|
| 기준 | 20,000문항, 0.6040, 0.770 | 10,000문항, 0.9623, 0.582 |
| 여러 층 입력 | 20,000문항, 0.5639, 0.762 | 14,000문항, 0.9630, 0.598 |
| 비선형 | 18,000문항, 0.5970, 0.778 | 20,000문항, 0.9625, 0.600 |

새 문항 922문항 (판정용):

| 조건 | 기준 | 여러 층 입력 | 비선형 |
|---|---|---|---|
| 잠재 메시지 | 0.771 | 0.791 | 0.768 |
| 대조: 지문을 안 읽은 2B의 메시지 | 0.589 | 0.586 | 0.587 |
| 다른 문항의 메시지 | 0.409 | 0.398 | 0.396 |
| D = 잠재 − 대조 | 0.182 [0.150, 0.214] | 0.205 [0.172, 0.235] | 0.181 [0.146, 0.213] |
| D − D_기준 | | +0.023 [−0.007, +0.054] | −0.001 [−0.036, +0.031] |

학습하지 않는 조건(새 문항): 메시지 없음 0.520, 2B 혼자 0.610, 텍스트 답 0.576, 근거 문장 0.657(300문항), 9B 자기 상태 이식 0.860, 지문 직접 읽기 0.859. 세 실행에서 문항 단위로 일치했다.

기존 test 1,000문항 (참고용, 네 번째 사용):

| 조건 | 기준 | 여러 층 입력 | 비선형 |
|---|---|---|---|
| 잠재 메시지 | 0.768 | 0.800 | 0.769 |
| 대조 | 0.573 | 0.599 | 0.586 |
| 다른 문항의 메시지 | 0.393 | 0.389 | 0.380 |
| D = 잠재 − 대조 | 0.195 [0.162, 0.230] | 0.201 [0.170, 0.234] | 0.183 [0.150, 0.215] |
| D − D_기준 | | +0.006 [−0.027, +0.036] | −0.012 [−0.044, +0.020] |

§17 판정:

1. 재현: 충족. 새 문항에서 D_기준 = +0.182 [+0.150, +0.214].
2. 형태 효과: 두 형태 모두 미충족. 여러 층 입력 +0.023 [−0.007, +0.054], 비선형 −0.001 [−0.036, +0.031].
3. 다음 단계: "둘 다 실패"에 해당한다. 사전에 정한 대로 넓은 채널(Phase 1d)로 간다.
4. 수렴 여부: 기준과 여러 층 입력의 잠재 arm, 비선형의 대조 arm은 마지막 시점이 선택됐다. 수렴하지 않았다. 여러 층 입력의 잠재 dev NLL은 끝까지 내려갔다(18,000문항 0.5825 → 20,000문항 0.5639).
5. 보고만 하는 것 (새 문항, 기준 / 여러 층 입력 / 비선형 순):
   - 잠재 − 메시지 없음: +0.252 [+0.214, +0.286] / +0.271 [+0.233, +0.307] / +0.248 [+0.209, +0.284]
   - 대조 − 메시지 없음: +0.069 [+0.037, +0.101] / +0.066 [+0.036, +0.100] / +0.067 [+0.034, +0.101]
   - 9B 자기 상태 이식 − 잠재: +0.089 [+0.062, +0.117] / +0.069 [+0.046, +0.097] / +0.092 [+0.065, +0.121]
   - 잠재 − 2B 혼자: +0.162 [+0.128, +0.193] / +0.181 [+0.148, +0.210] / +0.158 [+0.124, +0.189]
   - 잠재 − 근거 문장(300문항): +0.143 [+0.087, +0.207] / +0.150 [+0.093, +0.210] / +0.143 [+0.087, +0.203]
   - 다른 문항의 메시지 − 메시지 없음: −0.111 [−0.154, −0.074] / −0.121 [−0.163, −0.082] / −0.124 [−0.169, −0.085]
   - 기준 형태의 dev 곡선: §16 실행과 시점별 dev NLL 차이가 최대 0.015다(마지막 시점 0.6040 대 0.5889). 선택 시점은 같다(20,000문항).

사후 분석 (사전 등록하지 않음):

- 여러 층 입력은 잠재 arm 자체는 조금 낫다. 잠재끼리의 차이는 새 문항 +0.020 [+0.000, +0.039], test +0.032 [+0.011, +0.050]이고, 잠재 NLL은 새 문항 −0.069 [−0.097, −0.038], test −0.063 [−0.089, −0.037] 낮다. 그러나 D로 보면 새 문항 +0.023, test +0.006으로 둘 다 구간이 0을 포함한다. test에서는 대조군도 함께 올랐다(+0.026 [+0.001, +0.050]).
- NLL로 본 D는 새 문항에서 여러 층 입력이 −0.083 [−0.122, −0.041] 더 벌어졌지만 test에서는 −0.039 [−0.082, +0.005]다. 정확도가 사전 등록 지표이므로 판정은 바꾸지 않는다.
- 여러 층 입력의 D 증가는 구간 상한이 +0.054다. 통과했더라도 "0.05 미만: 혼합, Phase 1d"에 해당했을 크기다.
- 두 형태가 추가분을 실제로 썼는지 dev 32문항에서 쟀다. 여러 층 입력은 16층·22층 블록이 각각 delta 크기의 약 25%를 냈다(마지막 위치에서는 약 31~32%). 비선형은 MLP 가지가 선형 부분의 약 5%(마지막 위치 3%)에 그쳤다.
- 따라서 (가) 판정은 약하다. "0에서 시작한 잔차 MLP가 이 학습률과 20,000문항에서 거의 자라지 않았고 도움도 없었다"까지만 말할 수 있다. 비선형 사상이 원리적으로 소용없다는 뜻은 아니다.
- §17에서 걱정한 "2B의 결론이 넘어간 것인지"는 가리지 못했다. 2B 혼자 맞힌 문항과 틀린 문항으로 나눠 여러 층 입력 − 기준(잠재 정확도)을 보면 새 문항은 맞힌 쪽 +0.039 [+0.021, +0.060], 틀린 쪽 −0.011 [−0.047, +0.028]인데 test는 맞힌 쪽 +0.016 [−0.007, +0.037], 틀린 쪽 +0.057 [+0.023, +0.091]로 방향이 반대다.
- 새 문항 중 dev와 지문을 공유하는 667문항과 공유하지 않는 255문항 모두에서 D_기준의 구간이 0보다 위다(0.192 [0.151, 0.229], 0.157 [0.090, 0.216]).
- 같은 test에서 기준 형태의 D는 0.195로 §16의 0.176보다 높다. 잠재는 같고(0.768 대 0.772) 대조군이 낮아서다(0.573 대 0.596; 초기값이 8층에서 10층으로, 선택 시점이 20,000문항에서 10,000문항으로 바뀌었다). 실행 간 D 비교에는 대조군 선택에서 오는 0.02쯤의 흔들림이 있다.

읽는 법: 질문 위치만 쓰는 좁은 채널의 지문 고유 전달은 0.18~0.20이고, 학습량(§16), 사상의 비선형(이 설정에서), 송신 층 추가 어느 것으로도 구간 밖으로 움직이지 않았다. 남은 가설은 (다) "2B가 질문 위치에 모아 둔 내용 자체"다. 다만 남은 여지도 크지 않다. 잠재는 0.77~0.80이고 9B 자기 상태 이식은 0.85~0.86이라 Phase 1d가 얻을 수 있는 최대 폭은 정확도 0.06~0.09다.

## 20. Phase 1d 설계 (넓은 채널)

2026-11-16, Phase 1d 결과를 보기 전에 고정한다.

### 무엇을 가르나

좁은 채널은 2B가 질문 위치에 모아 둔 것만 보낸다. 넓은 채널은 2B의 **지문 위치** 상태를 보내고, 질문에 맞는 내용을 골라 읽는 일은 9B가 한다. 두 가지를 가른다.

- (다) 좁은 채널에 없던 내용이 2B의 지문 위치 상태에는 있고 9B가 쓸 수 있는가.
- 그 이득이 2B의 계산에서 오는가, 토큰을 다른 표기로 중계한 것뿐인가.

이 실험이 답하지 못하는 것:

- 넓은 채널은 텍스트 전달보다 빠르거나 정확하다는 것을 보일 수 없다. 9B가 지문 길이만큼의 위치(새 문항 중앙값 246토큰)를 더 처리하므로 위치 수가 지문을 텍스트로 주는 경우와 같고, 상한도 "지문 직접 읽기"다. 진단 실험이다.
- 지문은 질문보다 앞에 있으므로 2B의 지문 위치 상태는 질문과 무관하다. 넓은 채널에는 2B가 질문을 보고 한 계산이 전혀 들어 있지 않다. §9에서 미뤄 둔 "질문을 모르는 보내는 쪽"과 같은 설정이다.

### 채널

- 보내는 쪽 입력은 그대로다: BOS + 지문 접두 + 질문 부분.
- 받는 쪽 입력: BOS + 채움 토큰 P개 + 질문 부분. P는 지문 접두("Passage:\n…\n\n")의 토큰 수라서 양쪽 길이와 위치가 1:1로 맞는다. 채움 토큰은 "\n" 한 토큰이다.
- 메시지: 2B k층 출력 중 지문 접두 위치 P개의 상태.
- 주입: 9B j층 출력의 같은 P개 위치를 `x·W + b`로 **교체**한다(더하지 않는다). 채움 토큰 위치의 9B 상태는 내용이 없으므로 남길 이유가 없다. 질문 위치에는 아무것도 넣지 않는다.
- 사상은 좁은 채널과 같은 2304→3584 아핀 사상 하나다(약 826만 파라미터).

### 변형

| 변형 | 2B에서 읽는 것 | 역할 |
|---|---|---|
| 넓은 채널 | 지문을 읽은 2B의 k층 지문 위치 상태 | 본 조건 |
| 넓은 대조 | 지문 자리에 채움 토큰을 읽은 2B의 k층 같은 위치 상태 | 과제 적응만의 효과. 내용이 문항과 무관하므로 학습된 프리픽스와 같다 |
| 임베딩 중계 | 지문 토큰의 2B 입력 임베딩(층을 하나도 거치지 않음) | 2B의 계산 없이 토큰만 넘겼을 때 |

학습하지 않는 조건을 둘 더 잰다. 넓은 바닥(채움 토큰만, 주입 없음)과 9B 자기 지문 상태 이식(9B가 지문을 직접 읽었을 때의 j층 지문 위치 상태로 교체)이다.

### 절차

0. **주입 층 고르기 (학습 없음, dev 500문항)**: j ∈ {4, 8, 12, 16}에서 9B 자기 지문 상태 이식의 회복률 `R(j) = (이식 − 메시지 없음) / (지문 직접 읽기 − 메시지 없음)`을 잰다. `R ≥ 0.9`인 가장 깊은 j를 쓴다. 깊을수록 9B 자신의 지문 처리를 2B의 것으로 더 많이 대신하기 때문이다. 0.9를 넘는 j가 없으면 R이 가장 큰 j를 쓰고 그 사실을 적는다. 최대 R이 0.5 미만이면 멈추고 입력 배치부터 다시 본다.
1. **릿지 초기값**: train 2,000문항에서 `X` = 2B 상태, `Y` = 9B가 지문을 직접 읽었을 때의 j층 지문 위치 상태로 릿지 회귀한다. 넓은 채널은 k ∈ {4, 8, 12} × λ 3개 중 dev NLL이 가장 낮은 것을 고른다. 넓은 대조는 넓은 채널이 고른 k를 쓰고 λ만 고른다. 임베딩 중계도 λ만 고른다.
2. **스모크**: train·dev 앞 200문항으로 손실 발산 여부와 GPU 메모리를 본다. 발산하면 세 변형의 학습률을 똑같이 1/3로 낮추고 본 실행 전에 여기에 적는다. 변형을 한 번에 묶어 돌릴지 따로 돌릴지는 메모리를 보고 정한다.
3. **미세조정**: 세 변형을 같은 문항, 같은 순서로 학습한다. 9B의 정답 NLL, Adam, 학습률 1e-4, 16문항 누적, train 6,000문항 한 번 통과, dev 500문항을 0·2,000·4,000·6,000문항 시점에 평가, 변형별로 dev NLL이 가장 낮은 시점 선택. 백본은 동결이다.
4. **확인**: 새 문항에서 넓은 채널(+넓은 대조)과 임베딩 중계를 한 번씩 평가한다.

학습을 6,000문항으로 줄인 이유는 비용이다. 넓은 변형 하나가 문항당 처리하는 양(위치 수 × 주입 층 위의 층 수)이 좁은 채널의 8~11배다(고른 j에 따라 다르다).

### 확인 문항

- **새 문항 922개(판정용)**: §17과 같은 집합이다. 두 번째 사용이다. Phase 1c에서 한 번 판정에 썼지만 선택에는 쓴 적이 없고, 이번에도 릿지 선택과 시점 선택은 dev만 쓴다.
- 기존 test 1,000문항: 넓은 채널만 한 번 돌린다. 이전 표와 이어 보기 위한 참고용이며 판정에 쓰지 않는다.

### 판정 기준

새 문항, 정확도, 문항 단위 쌍체 부트스트랩 95% 구간. `D_넓은 = 넓은 채널 − 넓은 대조`. `D_좁은`은 §19 기준 형태의 D(같은 새 문항, 0.182)다.

1. **전달**: `D_넓은`의 하한 > 0.
2. **좁은 채널 대비**: `D_넓은 − D_좁은`의 하한 > 0이면 (다)를 지지한다. 좁은 쪽은 20,000문항, 넓은 쪽은 6,000문항을 학습했으므로 넓은 쪽에 불리한 비교다.
3. **2B의 계산**: `넓은 채널 − 임베딩 중계`의 하한 > 0이면 2B의 지문 처리가 쓰였다고 본다. 아니면 토큰 중계다.
4. **다음 단계**:
   - 2와 3 모두 통과: 빠진 내용은 2B의 지문 상태에 있고 2B의 계산이 쓰인다. 위치 수를 줄이는 쪽으로 간다(예: 질문 위치 상태로 지문 위치 상태를 골라 읽어 질문 위치에만 주입).
   - 2만 통과: 토큰 중계다. 좁은 채널의 한계는 2B의 질문 독해 자체로 본다. 채널을 더 넓히지 않고 좁은 채널 결과를 정리한다(예산을 맞춘 텍스트 기준선, 반대 방향).
   - 2 실패: 이 형태의 넓은 채널은 이 예산에서 좁은 채널을 넘지 못했다. 0단계 이식과 릿지 결과로 "옮기지 못한 것"과 "9B가 쓰지 못한 것"을 구분해 적는다. 넓은 채널의 dev NLL이 마지막 시점까지 내려갔으면 연장을 따로 설계한다.
5. **수렴 여부**: 선택된 시점이 마지막 시점이면 수렴하지 않은 것으로 적는다.
6. **보고만 하는 것**: 넓은 바닥 − 메시지 없음(채움 토큰의 영향), 넓은 대조 − 메시지 없음(과제 적응), 9B 자기 지문 상태 이식 − 넓은 채널, 지문 직접 읽기 − 넓은 채널, 넓은 채널 − 2B 혼자, 조건별 문항당 시간(지문 직접 읽기와 비교), 0단계 곡선, 릿지 단계의 dev 값.

### 해석할 때 주의

- 넓은 채널은 과제 손실로 학습하므로 학습하지 않은 조건(지문 직접 읽기 포함)을 넘을 수 있다. 과제 적응이 섞인 값이며, 깨끗한 비교는 같은 예산의 넓은 대조와의 차이뿐이다.
- 넓은 대조와 좁은 대조는 용량이 다르다. 넓은 대조는 위치 수백 개에 학습된 상태를 넣으므로 과제 적응을 더 많이 할 수 있다. 판정 2는 D끼리 비교하므로 이 차이는 넓은 쪽에 불리하게 작용한다.
- 판정 3이 통과해도 "2B의 생각이 넘어갔다"가 아니다. 2B가 질문 없이 한 지문 처리(문맥화)가 9B 하위 층의 같은 일을 대신했다는 뜻이다. 주장의 세기는 고른 j에 비례한다.
- 임베딩 중계가 넓은 채널과 같게 나오면, 넓은 채널의 성공은 모델 간 소통의 증거가 아니다.
- RACE는 한 지문에 여러 문항이 있어 같은 지문 메시지가 여러 번 나온다. 넓은 채널의 메시지는 질문과 무관하므로 그대로 반복된다.
- 단일 시드, 학습률 하나다.

### 하지 않는 것

- 좁은 채널과 넓은 채널의 결합.
- 다른 문항의 메시지. 지문 길이가 달라 위치가 맞지 않는다.
- 위치 수를 줄이는 압축, 9B 하위 층 생략(비용 절감 구현).
- 예산을 맞춘 텍스트 기준선, 학습률 스윕, 시드 반복.

비용 추정: 0단계 약 10분, 릿지 적합과 dev 선택 약 30분, 스모크 약 10분, 미세조정 2~2.5시간, 확인 3회 약 1시간. GPU를 나눠 쓰면 더 걸린다.

## 21. Phase 1d 실행

§20 설계 그대로다. 설정은 `configs/v1_0/gemma2_comm_1d.yaml`(`comm.phase1d`)이고, 릿지 λ 후보와 부트스트랩 설정은 `comm.phase1`의 것을 쓴다. 코드는 `src/v1_0/phase1d.py`다. 단계와 모드의 대응:

| 단계 | 모드 | 입력 | 출력 |
|---|---|---|---|
| 0. 주입 층 | `wide_oracle --split dev` | | `selection.json`의 `receiver_layer`, `recovery`, 경고 두 개 |
| 1. 릿지 적합 | `wide_ridge` | `--selection` 0단계 `selection.json` | `ridge.pt`, `ridge_fit.json` |
| 1. 릿지 dev 선택 | `wide_dev` | `--ridge-path` 릿지 적합의 `ridge.pt` | `selection.json`(wide, control, emb) |
| 2. 스모크 | `phase1d --max-examples 200` | 릿지 dev 선택의 `selection.json` | 본 실행과 같은 파일 |
| 3. 미세조정 | `phase1d` | `--selection` 릿지 dev 선택의 `selection.json` | `maps.pt`, `history.csv`, `selection_wide.json`, `selection_emb.json`, `checkpoint.pt` |
| 4. 확인 | `phase1 --split fresh\|test` | `--selection` 3단계 선택 파일 | 기존 확인 경로와 같은 `rows.jsonl`, `results.json`, 보고서 |

```
# 디버그 스모크 (가중치 불필요, CPU)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode wide_oracle --split dev --output-dir outputs/v1_0_smoke/p1d/oracle_dev
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode wide_ridge --selection outputs/v1_0_smoke/p1d/oracle_dev/selection.json --output-dir outputs/v1_0_smoke/p1d/ridge
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode wide_dev --ridge-path outputs/v1_0_smoke/p1d/ridge/ridge.pt --output-dir outputs/v1_0_smoke/p1d/ridge_dev
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1d --selection outputs/v1_0_smoke/p1d/ridge_dev/selection.json --output-dir outputs/v1_0_smoke/p1d/phase1d
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1 --split fresh --selection outputs/v1_0_smoke/p1d/phase1d/selection_wide.json --output-dir outputs/v1_0_smoke/p1d/fresh_wide

# 0단계: 주입 층 고르기 (dev 500문항, 학습 없음)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1d.yaml --mode wide_oracle --split dev --output-dir outputs/v1_0/phase1d_oracle_dev --report-path notes/v1_0/phase1d_oracle_dev_report.md
# 1단계: 릿지 적합 (train 2,000문항, j는 0단계 selection.json에서 읽는다)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1d.yaml --mode wide_ridge --selection outputs/v1_0/phase1d_oracle_dev/selection.json --output-dir outputs/v1_0/phase1d_ridge
# 1단계: 릿지 dev 선택 (중단 시 같은 명령으로 재개)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1d.yaml --mode wide_dev --ridge-path outputs/v1_0/phase1d_ridge/ridge.pt --output-dir outputs/v1_0/phase1d_ridge_dev --report-path notes/v1_0/phase1d_ridge_dev_report.md
# 2단계: 실모델 200문항 스모크 (train과 dev를 모두 200문항으로 자른다; 로그의 train NLL과 free_gb를 본다)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1d.yaml --mode phase1d --selection outputs/v1_0/phase1d_ridge_dev/selection.json --max-examples 200 --output-dir outputs/v1_0/phase1d_smoke
# 3단계: 미세조정 (중단 시 같은 명령으로 재개)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1d.yaml --mode phase1d --selection outputs/v1_0/phase1d_ridge_dev/selection.json --output-dir outputs/v1_0/phase1d --report-path notes/v1_0/phase1d_dev_report.md
# 4단계: 새 문항 (판정용). 넓은 채널을 좁은 채널 기준 실행과 비교하고, 임베딩 중계를 넓은 채널과 비교한다
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1d.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1d/selection_wide.json --reference-rows outputs/v1_0/phase1c_fresh_linear/rows.jsonl --output-dir outputs/v1_0/phase1d_fresh_wide --report-path notes/v1_0/phase1d_fresh_wide_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1d.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1d/selection_emb.json --reference-rows outputs/v1_0/phase1d_fresh_wide/rows.jsonl --output-dir outputs/v1_0/phase1d_fresh_emb --report-path notes/v1_0/phase1d_fresh_emb_report.md
# 기존 test 1,000문항, 넓은 채널만 (참고용, 판정에 쓰지 않는다)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1d.yaml --mode phase1 --split test --selection outputs/v1_0/phase1d/selection_wide.json --output-dir outputs/v1_0/phase1d_test_wide --report-path notes/v1_0/phase1d_test_wide_report.md
```

메모리가 모자라면 `comm.phase1d.batch_variants: false`로 두면 세 변형을 따로 수신 모델에 통과시킨다(계산은 같고 최대 메모리가 낮다). 이 값은 체크포인트 서명에 들어가므로 바꾼 뒤에는 새 `--output-dir`을 쓴다.

§20 판정과 출력 항목 (모두 `results.json`의 `bootstrap.<이름>.correct`):

1. 전달(`D_넓은` 하한 > 0): `phase1d_fresh_wide`의 `latent_ridge_minus_latent_ridge_noctx`(`criteria.latent_ridge_minus_noctx_ci_above_zero`).
2. 좁은 채널 대비(`D_넓은 − D_좁은` 하한 > 0): `phase1d_fresh_wide`의 `latent_minus_noctx_minus_reference`. 기준 행은 §19 기준 형태의 새 문항 실행이다.
3. 2B의 계산(`넓은 채널 − 임베딩 중계` 하한 > 0): `phase1d_fresh_emb`의 `latent_ridge_minus_reference_latent_ridge`는 임베딩 중계 − 넓은 채널이다. 이 값의 **상한 < 0**이면 통과다.
5. 수렴 여부: `phase1d/results.json`의 `selection[*].examples_seen`이 6,000이면 마지막 시점이다.
6. 보고만 하는 것: `wide_floor_minus_floor`(채움 토큰의 영향), `latent_ridge_noctx_minus_floor`(과제 적응), `oracle_wide_minus_latent_ridge`, `ceiling_minus_latent_ridge`, 조건별 `median_seconds`, 0단계 `recovery`, 릿지 dev 표. 넓은 채널 − 2B 혼자는 1d 행에 `sender_alone`이 없어 코드가 계산하지 않는다. 같은 새 문항의 `phase1c_fresh_linear/rows.jsonl`의 `sender_alone_correct`와 문항 단위로 맞춰 따로 계산한다.

구현에서 정한 것:

- 지문 위치는 보내는 쪽 입력의 1..P(BOS 다음, 질문 부분 앞)다. 2B 상태는 보내는 쪽 입력 전체(지문+질문)를 돌려 지문 위치만 읽는다. 인과 주의 때문에 BOS+지문만 돌린 것과 같고, 릿지·학습·확인이 모두 같은 함수(`sender_parts`)를 쓴다.
- 넓은 대조는 받는 쪽 넓은 입력(BOS + 채움 토큰 P개 + 질문)을 2B에 넣은 k층 상태, 임베딩 중계는 2B 입력 임베딩(`prepare_from_input_ids`가 내는 값, √d 배율 포함)이다. 코드에서는 "층 −1"로 다룬다.
- 릿지 키: `wide@k,j,λ`, `control@k,j,λ`, `emb@-1,j,λ`. 미세조정 키: `wide@k,j,1d-lr…-n…`, `control@k,j,1d-lr…-n…`, `emb@-1,j,1d-lr…-n…`. 선택 파일은 `channel: wide`를 담고, 확인 경로는 이 값을 보고 넓은 채널 행(`floor`, `ceiling`, `wide_floor`, `oracle_wide`, `latent_ridge`, `latent_ridge_noctx`)을 만든다. `latent_ridge`는 선택 파일의 ctx(넓은 채널 또는 임베딩 중계), `latent_ridge_noctx`는 넓은 대조다.
- 0단계에서 R이 같은 층이 여럿이면 더 깊은 층을 고른다. 0.9를 넘는 층이 없으면 `no_layer_reaches_min_recovery`, 최대 R이 0.5 미만이면 `stop_max_recovery_below`가 참이 된다(멈출지는 사람이 정한다).
- 0단계와 릿지 dev 선택은 `rows.jsonl`을 한 줄씩 남기므로 중단되면 같은 명령으로 이어 간다. 릿지 적합은 이어 가지 않는다.
- 미세조정의 dev 캐시는 CPU에 두고 평가할 때 문항 단위로 GPU에 올린다. 디버그 설정의 채움 문자열은 "~"다(디버그 토크나이저는 공백을 버려 "\n"이 0토큰이 된다).

## 22. Phase 1d 결과 (2026-11-17)

보고서는 `phase1d_oracle_dev_report.md`, `phase1d_ridge_dev_report.md`, `phase1d_dev_report.md`, `phase1d_fresh_wide_report.md`·`phase1d_fresh_emb_report.md`(판정용), `phase1d_test_wide_report.md`(참고용)다. GPU가 비어 있어 0단계 5분, 릿지 적합 11분, 릿지 dev 선택 9분, 미세조정 37분, 확인 3회 32분이 걸렸다.

0단계 (dev 500문항): 메시지 없음 0.536, 지문 직접 읽기 0.864, 넓은 바닥 0.522. 9B 자기 지문 상태 이식의 회복률은 4층 0.982, 8층 0.933, 12층 0.756, 16층 0.372다. 규칙에 따라 j = 8을 골랐다.

릿지 단계 (dev 500문항, 과제 손실 학습 없음):

| 변형 | 선택 | train R² | dev 정확도 | dev NLL |
|---|---|---|---|---|
| 넓은 채널 | 2B 8층, λ 0.01 | 0.683 | 0.840 | 0.5059 |
| 임베딩 중계 | λ 0.001 | 0.488 | 0.722 | 0.7778 |
| 넓은 대조 | 2B 8층, λ 0.1 | 0.038 | 0.534 | 1.1162 |

넓은 채널은 릿지만으로 9B 자기 지문 상태 이식(0.842)과 같은 수준이다. 송신 층 4·8·12의 dev NLL은 0.519, 0.506, 0.522로 비슷했다.

스모크 (200문항): 발산 없음. 학습률 1e-4와 세 변형 묶음 실행을 그대로 썼다. 최대 GPU 메모리는 20.8GB였다.

미세조정 dev 선택: 넓은 채널 4,000문항(dev NLL 0.2971, 정확도 0.900), 넓은 대조 6,000문항(0.9370, 0.590), 임베딩 중계 6,000문항(0.3678, 0.882).

새 문항 922개 (판정용):

| 조건 | 정확도 |
|---|---|
| 메시지 없음 | 0.520 |
| 넓은 바닥 (채움 토큰만) | 0.516 |
| 넓은 대조 | 0.601 |
| 좁은 채널 (§19 기준 형태) | 0.771 |
| 9B 자기 지문 상태 이식 (8층) | 0.839 |
| 지문 직접 읽기 | 0.859 |
| 임베딩 중계 | 0.869 |
| 넓은 채널 | 0.897 |

§20 판정:

1. 전달: 충족. `D_넓은` = +0.296 [+0.262, +0.329].
2. 좁은 채널 대비: 충족. `D_넓은 − D_좁은` = +0.114 [+0.079, +0.154]. (다)를 지지한다.
3. 2B의 계산: 충족. 넓은 채널 − 임베딩 중계 = +0.028 [+0.013, +0.044].
4. 다음 단계: "2와 3 모두 통과"에 해당한다. 사전에 정한 대로 위치 수를 줄이는 쪽으로 간다.
5. 수렴 여부: 넓은 채널은 마지막 시점이 아닌 4,000문항이 선택됐다. 넓은 대조와 임베딩 중계는 마지막 시점(6,000문항)이 선택돼 수렴하지 않았다.
6. 보고만 하는 것:
   - 넓은 바닥 − 메시지 없음: −0.003 [−0.028, +0.017]. 채움 토큰의 영향은 구분되지 않는다.
   - 넓은 대조 − 메시지 없음: +0.081 [+0.048, +0.112].
   - 9B 자기 지문 상태 이식 − 넓은 채널: −0.057 [−0.079, −0.036].
   - 지문 직접 읽기 − 넓은 채널: −0.038 [−0.059, −0.018]. 넓은 채널이 더 높다. 과제 적응이 섞인 값이다(§20 주의).
   - 넓은 채널 − 2B 혼자: +0.287 [+0.257, +0.318].
   - 문항당 시간(중앙값): 메시지 없음 0.104초, 지문 직접 읽기 0.104초, 넓은 채널 약 0.126초(9B 0~8층 몫을 더한 추정). 이 GPU에서는 질문만 읽는 경우와 지문까지 읽는 경우의 시간이 같게 나와, 위치 수 차이가 시간으로 드러나지 않았다.
   - 기존 test 1,000문항: 넓은 채널 0.894, 넓은 대조 0.607, `D_넓은` = +0.287 [+0.255, +0.317], `D_넓은 − D_좁은` = +0.092 [+0.054, +0.127].

사후 분석 (사전 등록하지 않음):

- 넓은 채널의 이득 대부분은 임베딩 중계로도 얻는다. `D_임베딩` = +0.268 [+0.233, +0.302]로 `D_넓은`의 약 90%이고, 임베딩 중계만으로도 좁은 채널보다 +0.086 [+0.050, +0.124] 높다. 2B의 지문 처리가 더한 것은 정확도 +0.028, NLL −0.078 [−0.108, −0.051]이다.
- 판정 3은 통과했지만 약하게 읽어야 한다. 임베딩 중계는 수렴하지 않았고(dev NLL 0.3913 → 0.3722 → 0.3678), 넓은 채널은 4,000문항에서 멈췄다. 학습을 늘리면 차이가 더 줄 수 있다. dev 정확도 차이는 0.058 → 0.016 → 0.014로 줄었다.
- 릿지 단계에서는 차이가 컸다(dev 0.840 대 0.722). 과제 손실 학습이 임베딩 중계를 끌어올렸다. 9B가 8층 위에서 문맥화를 다시 하는 것으로 보이지만 직접 확인하지는 않았다.
- 넓은 채널은 좁은 채널의 9B 자기 상태 이식(0.860)보다도 +0.037 [+0.016, +0.057] 높다. 학습하지 않은 조건과의 비교라 과제 적응이 섞여 있다.
- §19에서 넓은 채널의 최대 폭을 0.06~0.09로 추정한 것은 틀렸다. 넓은 채널은 좁은 채널보다 +0.126 [+0.102, +0.153] 높았다. 과제 손실로 학습한 채널은 학습하지 않은 조건(자기 상태 이식, 지문 직접 읽기)을 넘을 수 있어서 그 조건들은 상한이 아니다.
- 넓은 대조와 좁은 대조의 차이는 +0.012 [−0.018, +0.039]로 구분되지 않는다. 위치 수백 개에 학습된 상태를 넣어도 지문 없이 얻는 과제 적응은 늘지 않았다.
- dev와 지문을 공유하는 667문항과 공유하지 않는 255문항에서 `D_넓은 − D_좁은`은 +0.112 [+0.069, +0.159], +0.118 [+0.039, +0.192]로 같다.

읽는 법: 좁은 채널에 없던 내용은 2B의 지문 위치 상태에 있었고 9B가 쓸 수 있었다. 지문 고유 전달이 0.18에서 0.30으로 늘었다. 그러나 그 이득의 약 90%는 2B가 한 층도 계산하지 않은 임베딩을 넘겨도 나온다. 넓은 채널은 "2B가 읽은 것을 9B에 넘겼다"기보다 "9B가 다른 표기로 된 지문을 직접 읽었다"에 가깝고, 위치 수도 지문을 텍스트로 주는 경우와 같다. 좁은 채널의 한계는 채널의 폭이 아니라 2B가 질문 위치에 모으는 내용에 있다는 것까지가 이 실험의 결론이다.

## 23. Phase 1e 설계 (질문 위치로 골라 읽기)

2026-11-17, Phase 1e 결과를 보기 전에 고정한다.

### 무엇을 가르나

넓은 채널(§22)은 빠진 내용이 2B의 지문 위치 상태에 있음을 보였지만 9B가 지문 길이만큼의 위치를 더 처리했다. Phase 1e는 받는 쪽 추가 위치를 0개로 되돌린다. 작은 주의(attention) 모듈 하나가 2B의 질문 위치 상태를 질의로 삼아 2B의 지문 위치 상태를 골라 읽고, 그 결과를 좁은 채널 메시지에 더해 9B의 **질문 위치에만** 넣는다.

- 지문 위치의 내용을 질문 위치 메시지로 압축해 옮길 수 있는가.
- 그때 2B의 지문 처리가 쓰이는가, 모듈이 토큰 임베딩에서 직접 읽는가.

9B 자기 상태 이식은 질문 위치 20층 한 곳으로 0.860에 닿으므로(§19), 받는 자리는 내용을 다 담을 수 있다.

### 채널

`delta = x_q·W + b + Reader(x_q, x_p)`를 9B 20층 출력의 질문 위치에 더한다(§17 기준 형태와 같은 자리).

- `x_q`: 2B 10층 질문 위치 상태(지문을 읽은 2B). `x_p`: 2B 8층 지문 위치 상태(§22에서 고른 층).
- Reader: 다중 헤드 교차 주의 한 층. 질의 `x̂_q·Wq`, 키 `x̂_p·Wk`(각 2304→256, 헤드 8개), 값 `x̂_p·Wv`(2304→1024), 출력 `·Wo`(1024→3584). `x̂`는 위치별 RMS로 나눈 입력이다. 편향과 위치 인코딩은 없다. 약 720만 파라미터로 선형 사상(826만)과 비슷하다.
- `Wo`는 0으로 시작한다. 0문항 시점의 출력은 릿지 해(`ctx@10,20,0.001`)와 같다.

### 변형 (같은 문항, 같은 순서로 함께 학습)

| 변형 | 질의 | 키·값 | 역할 |
|---|---|---|---|
| 읽기 | 지문을 읽은 2B의 질문 위치 상태 | 2B 8층 지문 위치 상태 | 본 조건 |
| 임베딩 읽기 | 위와 같음 | 지문 토큰의 2B 입력 임베딩 | 2B의 지문 처리 없이 모듈이 직접 읽는 경우 |
| 읽기 대조 | 지문을 안 읽은 2B의 질문 위치 상태 | 채움 토큰을 읽은 2B의 8층 상태 | 과제 적응만의 효과 (초기값 `noctx@10,20,0.1`) |

그 밖은 §17과 같다: train 20,000문항 한 번 통과, Adam, 학습률 1e-4, 16문항 누적, dev 500문항을 2,000문항마다 평가, 변형별 dev NLL 최저 시점 선택, 백본 동결. 본 실행 전에 200문항 스모크를 돌린다. 발산하면 Reader 파라미터의 학습률만 1/3로 낮추고 여기에 적는다.

기준 형태(선형)는 다시 학습하지 않는다. §19의 같은 설정·같은 문항 순서 실행을 기준으로 쓴다.

### 확인 문항과 판정 기준

새 문항 922개(세 번째 사용, 선택에는 쓴 적 없음), 정확도, 쌍체 부트스트랩 95% 구간. `D_X = X − 읽기 대조`. `D_좁은` = §19 기준 형태(0.182), `D_넓은` = §22(0.296). 기존 test 1,000문항은 읽기 변형만 참고용으로 돌린다.

1. **전달**: `D_읽기`의 하한 > 0.
2. **압축**: `D_읽기 − D_좁은`의 하한 > 0이면 지문 위치의 내용이 질문 위치 메시지로 옮겨졌다고 본다.
3. **2B의 계산**: `읽기 − 임베딩 읽기`의 하한 > 0이면 2B의 지문 처리가 쓰였다고 본다.
4. **다음 단계**:
   - 2 통과, 회수율 `(D_읽기 − D_좁은) / (D_넓은 − D_좁은)`이 0.5 이상: 추가 위치 0개 채널이 넓은 채널 이득의 절반 이상을 얻는다. 채널 탐색을 멈추고 결과를 정리한다(예산을 맞춘 텍스트 기준선, 시드 반복).
   - 2 통과, 회수율 0.5 미만: 혼합. Reader 용량(층 수·폭)을 한 번 더 민다.
   - 2 실패: Reader 가지가 delta 크기에서 차지하는 비중을 본다. 10% 미만이면 "학습이 가지를 키우지 못했다"로 적고 판정을 보류한다. 10% 이상이면 이 예산의 주의 한 층으로는 압축하지 못한 것으로 적는다.
5. **수렴 여부**: 선택 시점이 마지막 시점이면 수렴하지 않은 것으로 적는다.
6. **보고만 하는 것**: 변형별 잠재 − 메시지 없음, 대조 − 메시지 없음, 9B 자기 상태 이식과의 간격, 2B 혼자 대비, 다른 문항의 메시지, Reader 가지의 비중, 문항당 시간.

### 해석할 때 주의

- Reader는 그 자체가 학습된 작은 독해 모듈이다. 판정 2가 통과해도 "2B의 생각이 넘어갔다"가 아니라 "2B 상태 위에서 학습한 한 층짜리 읽기가 9B에 쓸모 있는 것을 뽑았다"이다. 임베딩 읽기가 읽기와 같게 나오면 2B의 지문 처리는 쓰이지 않은 것이다.
- 임베딩 읽기에서도 질의는 지문을 읽은 2B의 상태다. 판정 3은 2B의 지문 위치 처리만 가른다.
- §19의 비선형 형태는 0에서 시작한 가지가 선형 부분의 5%까지만 자랐다. 같은 일이 일어날 수 있어 판정 4에 비중 확인을 넣었다.
- 읽기 대조의 키·값은 문항과 무관하다(§20). 대조의 Reader는 학습된 상수 벡터 묶음처럼 동작한다.
- 다른 문항의 메시지는 질문 위치 상태와 지문 위치 상태를 모두 기증 문항 것으로 바꾼다.
- 단일 시드, 학습률 하나. 좁은 채널 기준은 다른 실행(§19)이다. 같은 문항 순서지만 bf16 반올림 차이는 있다.

### 하지 않는 것

Reader 여러 층, 헤드·폭 스윕, 9B 쪽 주입 층 추가, 예산을 맞춘 텍스트 기준선, 시드 반복.

비용 추정: 학습 1.5~2시간(GPU가 비어 있을 때), 확인 3회 약 1시간 15분.

## 24. Phase 1e 실행

§23 설계 그대로다. 설정은 `configs/v1_0/gemma2_comm_1e.yaml`(`comm.phase1e`; 채움 토큰은 `comm.phase1d.filler_text`)이고, 코드는 `src/v1_0/phase1e.py`와 `phase1.py`의 `reader_out`/`apply_map`이다. 읽기·임베딩 읽기·읽기 대조를 수신 모델 배치 패스 한 번으로 함께 학습하고(`_finetune`), 확인은 좁은 채널 확인 경로(`--mode phase1`, 기존 조건 전부)를 그대로 쓴다. 학습은 dev 평가마다 `checkpoint.pt`를 남기므로 중단되면 같은 명령으로 이어 간다.

```
# 디버그 스모크 (가중치 불필요, CPU)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode ridge --output-dir outputs/v1_0_smoke/p1e/ridge
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1e --ridge-path outputs/v1_0_smoke/p1e/ridge/ridge.pt --output-dir outputs/v1_0_smoke/p1e/phase1e
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1 --split fresh --selection outputs/v1_0_smoke/p1e/phase1e/selection_reader.json --output-dir outputs/v1_0_smoke/p1e/fresh_reader

# 실모델 200문항 스모크 (train과 dev를 모두 200문항으로 자른다; train NLL, reader_share, free_gb를 본다)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1e.yaml --mode phase1e --ridge-path outputs/v1_0/phase1_ridge/ridge.pt --max-examples 200 --output-dir outputs/v1_0/phase1e_smoke
# 본 학습 + dev 선택
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1e.yaml --mode phase1e --ridge-path outputs/v1_0/phase1_ridge/ridge.pt --output-dir outputs/v1_0/phase1e --report-path notes/v1_0/phase1e_dev_report.md
# 새 문항 (판정용): 읽기를 좁은 채널 기준 실행과, 임베딩 읽기를 읽기와 비교한다
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1e.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1e/selection_reader.json --reference-rows outputs/v1_0/phase1c_fresh_linear/rows.jsonl --output-dir outputs/v1_0/phase1e_fresh_reader --report-path notes/v1_0/phase1e_fresh_reader_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1e.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1e/selection_reader_emb.json --reference-rows outputs/v1_0/phase1e_fresh_reader/rows.jsonl --output-dir outputs/v1_0/phase1e_fresh_reader_emb --report-path notes/v1_0/phase1e_fresh_reader_emb_report.md
# 기존 test 1,000문항, 읽기만 (참고용, 판정에 쓰지 않는다)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1e.yaml --mode phase1 --split test --selection outputs/v1_0/phase1e/selection_reader.json --output-dir outputs/v1_0/phase1e_test_reader --report-path notes/v1_0/phase1e_test_reader_report.md
```

스모크에서 발산하면 `comm.phase1e.reader_learning_rate`를 3.333e-5로 둔다(Wq·Wk·Wv·Wo에만 적용, W·b는 `learning_rate` 그대로). 이 값은 체크포인트 서명에 들어가므로 새 `--output-dir`을 쓴다.

§23 판정과 출력 항목 (`results.json`의 `bootstrap.<이름>.correct`):

1. 전달(`D_읽기` 하한 > 0): `phase1e_fresh_reader`의 `latent_ridge_minus_latent_ridge_noctx`.
2. 압축(`D_읽기 − D_좁은` 하한 > 0): `phase1e_fresh_reader`의 `latent_minus_noctx_minus_reference`(기준 행은 §19 기준 형태의 새 문항 실행).
3. 2B의 계산(`읽기 − 임베딩 읽기` 하한 > 0): `phase1e_fresh_reader_emb`의 `latent_ridge_minus_reference_latent_ridge`는 임베딩 읽기 − 읽기다. 이 값의 **상한 < 0**이면 통과다.
4. 다음 단계: 회수율의 분자는 판정 2의 `delta_mean`, 분모 `D_넓은 − D_좁은`은 §22의 +0.114다. Reader 가지의 비중은 `phase1e/results.json`의 `history[*].reader_share`(dev 질문 위치별 |Reader 출력| / |x·W + b|의 중앙값)이고, 선택된 시점의 읽기 행 값을 쓴다. 평가 로그 줄과 dev 보고서에도 나온다.
5. 수렴 여부: `phase1e/results.json`의 `selection[*].examples_seen`이 20,000이면 마지막 시점이다.
6. 보고만 하는 것: `latent_ridge_minus_floor`(잠재 − 메시지 없음), `latent_ridge_noctx_minus_floor`(대조 − 메시지 없음), `oracle_minus_latent_ridge`(9B 자기 상태 이식과의 간격), `latent_ridge_minus_sender_alone`, `latent_ridge_shuffled_minus_floor`(다른 문항의 메시지), `reader_share`, 조건별 `median_seconds`. 임베딩 읽기의 같은 값은 `phase1e_fresh_reader_emb`에 있다.

구현에서 정한 것:

- Reader 가중치는 헤드별로 저장한다: `Wq`·`Wk` [헤드, 2304, 32], `Wv` [헤드, 2304, 128], `Wo` [1024, 3584]. `nn.Linear(2304, 256)` 등의 기본 초기화를 `training.seed`로 한 번 만들어 출력 차원을 헤드 순서로 자른 것이며, 세 변형이 같은 값에서 시작한다. 헤드 수는 가중치 모양에서 읽으므로 사상 파일에 따로 적지 않는다.
- 질의·키·값 입력은 위치별 RMS로 나눈다(`RMS_EPS`, 비선형 형태와 같다). 주의 점수는 √32로 나누고 지문 위치 P개에 대해 softmax한다. 계산은 float32다.
- 키: `reader@10,20,1e-lr…-n…`, `reader_emb@10,20,1e-lr…-n…`, `control@10,20,1e-lr…-n…`. 선택 파일에는 `passage_layer`(8, 임베딩 읽기는 −1)와 `filler_id`가 들어간다. 확인 경로는 ctx 사상에 실제 지문을 읽은 2B의 지문 위치 상태를, noctx 사상에 채움 토큰 입력의 상태를 넣는다. 다른 문항의 메시지는 기증 문항의 질문 위치 상태(길이 처리는 기존과 같음)와 기증 문항의 지문 위치 상태를 함께 쓴다.
- 확인 경로의 시간: `latent_ridge`와 `latent_ridge_noctx`의 초에는 지문 위치 상태를 위한 2B 실행(8층까지) 시간이 더해진다.
- 학습 중 2B는 지문+질문을 한 번만 돌려 10층 질문 위치, 8층 지문 위치, 입력 임베딩을 함께 읽는다.

## 25. Phase 1e 결과 (2026-11-17)

보고서는 `phase1e_dev_report.md`, `phase1e_fresh_reader_report.md`·`phase1e_fresh_reader_emb_report.md`(판정용), `phase1e_test_reader_report.md`(참고용)다. 스모크(200문항)에서 발산이 없어 학습률 1e-4를 그대로 썼다. 학습 63분, 확인 3회 36분이 걸렸다.

dev 선택: 읽기 20,000문항(dev NLL 0.5977, 정확도 0.768), 임베딩 읽기 20,000문항(0.5921, 0.778), 읽기 대조 18,000문항(0.9635, 0.590). §19 기준 형태는 0.6040, 0.770이었다.

새 문항 922개 (판정용):

| 조건 | 읽기 | 임베딩 읽기 | 기준 형태 (§19) |
|---|---|---|---|
| 잠재 메시지 | 0.766 | 0.765 | 0.771 |
| 대조 | 0.592 | 0.592 | 0.589 |
| D = 잠재 − 대조 | 0.174 [0.141, 0.207] | 0.172 [0.140, 0.206] | 0.182 [0.150, 0.214] |

§23 판정:

1. 전달: 충족. `D_읽기` = +0.174 [+0.141, +0.207].
2. 압축: 미충족. `D_읽기 − D_좁은` = −0.009 [−0.036, +0.020]. 잠재끼리의 차이도 −0.005 [−0.018, +0.009]다.
3. 2B의 계산: 미충족. 읽기 − 임베딩 읽기 = +0.001 [−0.012, +0.014].
4. 다음 단계: "2 실패"다. Reader 가지의 비중은 읽기 5.5%, 임베딩 읽기 3.4%, 읽기 대조 11.1%(선택 시점 근처, dev 질문 위치 중앙값)다. 읽기는 10% 미만이므로 사전에 정한 대로 "학습이 가지를 키우지 못했다"로 적고 판정을 보류한다. 회수율은 0에 가깝다(−0.009 / 0.114).
5. 수렴 여부: 읽기와 임베딩 읽기는 마지막 시점이 선택돼 수렴하지 않았다.
6. 보고만 하는 것 (읽기, 새 문항): 잠재 − 메시지 없음 +0.246 [+0.208, +0.282], 대조 − 메시지 없음 +0.072, 9B 자기 상태 이식 − 잠재 +0.094 [+0.066, +0.123], 잠재 − 2B 혼자 +0.156 [+0.121, +0.187], 다른 문항의 메시지 − 메시지 없음 −0.088 [−0.131, −0.048]. 기존 test 1,000문항: 잠재 0.773, 대조 0.590, `D_읽기 − D_좁은` = −0.012 [−0.040, +0.016].

읽는 법: 이 설정의 Reader는 좁은 채널에 아무것도 더하지 못했다. 그러나 가지가 메시지 크기의 5%까지만 자랐으므로 "주의 한 층으로는 압축할 수 없다"는 결론은 내릴 수 없다. §19의 비선형 형태와 같은 양상이다. 0에서 시작한 가지는 학습률 1e-4, 20,000문항에서 두 번 모두 자라지 않았다. 넓은 채널(§22)에서는 같은 2B 상태가 릿지 초기값만으로 9B에 쓰였으므로, 차이는 내용이 아니라 초기화와 학습 쪽에 있을 가능성이 크다(확인하지 않았다).

## 26. Phase 1f 설계 (읽기 모듈 재시험)

2026-11-17, Phase 1f 결과를 보기 전에 고정한다.

### 왜 다시 하나

§25의 Reader는 메시지 크기의 5.5%까지만 자라서 "압축할 수 없다"와 "학습이 가지를 키우지 못했다"를 가르지 못했다. 원인으로 보는 것은 학습 신호다. 과제 손실은 문항당 4지선다 하나의 스칼라이고, `Wo`가 0인 동안은 주의 가중치(`Wq`, `Wk`)에 기울기가 가지 않으며, 최적화 걸음은 1,250번뿐이었다.

Phase 1f는 Reader에게 촘촘한 신호를 먼저 준다. 9B가 지문을 직접 읽었을 때 질문 위치 20층에 생기는 변화(자기 상태 이식에 쓰는 값, 이것만 넣어도 0.860)를 목표로 삼아 회귀로 먼저 학습하고, 그다음 과제 손실로 미세조정한다. 릿지 초기값이 선형 사상에 해 주던 일을 Reader에도 해 주는 것이다.

### 채널과 변형

채널은 §23과 같다: `delta = x_q·W + b + Reader(x_q, x_p)`를 9B 20층 질문 위치에 더한다. 받는 쪽 추가 위치는 0개다. Reader 구조와 크기도 §23과 같다.

| 변형 | Reader | 역할 |
|---|---|---|
| 선형 | 없음 | 같은 절차를 거친 좁은 채널 기준 |
| 선형 대조 | 없음, 지문을 안 읽은 2B | 선형의 과제 적응 |
| 읽기 | 2B 8층 지문 위치 상태 | 본 조건 |
| 임베딩 읽기 | 지문 토큰의 2B 입력 임베딩 | 2B의 지문 처리 없이 |
| 읽기 대조 | 지문을 안 읽은 2B, 채움 토큰 상태 | 읽기의 과제 적응 |

기준을 §19 실행에서 빌리지 않고 같은 실행 안에 둔다. 1단계 회귀가 선형 사상에도 득이 될 수 있어서, 절차가 같은 기준이 필요하다.

### 절차

1. **1단계, 회귀 (9B 역전파 없음)**: 목표 `Y` = 9B 20층 질문 위치에서 (지문을 읽었을 때 상태 − 안 읽었을 때 상태). 손실은 `delta`와 `Y`의 평균제곱오차. 모든 변형이 릿지 초기값(`ctx@10,20,0.001`, `noctx@10,20,0.1`)과 `Wo = 0`에서 시작한다. train 20,000문항 한 번 통과, Adam, 4문항 누적(5,000걸음), `W, b`의 학습률 1e-4. Reader 파라미터의 학습률은 1e-4와 1e-3 두 값을 함께 돌리고(읽기·임베딩 읽기·읽기 대조 각각) dev 평균제곱오차가 낮은 쪽을 고른다. dev 500문항을 2,000문항마다 평가하고 변형별로 dev 평균제곱오차가 가장 낮은 시점을 쓴다. 평가 때마다 9B에 주입한 dev 정확도·NLL과 Reader 가지 비중도 남긴다.
2. **2단계, 과제 손실 미세조정**: 1단계에서 고른 사상에서 시작해 §23과 같은 조건으로 학습한다(같은 train 20,000문항 한 번 더, 정답 NLL, 학습률 1e-4, 16문항 누적, dev NLL 최저 시점 선택). Reader 파라미터의 학습률도 1e-4다.
3. **스모크**: 두 단계 모두 본 실행 전에 200문항으로 발산 여부를 본다. 발산하면 해당 단계의 Reader 학습률을 1/3로 낮추고 여기에 적는다.
4. **확인**: 새 문항에서 선형, 읽기(선형 기준), 임베딩 읽기(읽기 기준)를 평가한다.

### 확인 문항과 판정 기준

새 문항 922개(네 번째 사용, 선택에는 쓴 적 없음), 정확도, 쌍체 부트스트랩 95% 구간. `D_X = X − X의 대조`. 여러 번 쓴 집합이므로, 한 번도 쓰지 않은 test 나머지(test 1,000문항을 뽑은 순열의 나머지, 약 430문항)에서 선형과 읽기를 한 번씩 돌려 보고한다. 판정에는 쓰지 않는다.

1. **전제, 가지가 자랐는가**: 2단계 선택 시점에서 읽기의 Reader 가지 비중이 10% 이상.
2. **압축**: `D_읽기 − D_선형`의 하한 > 0.
3. **2B의 계산**: `읽기 − 임베딩 읽기`의 하한 > 0.
4. **다음 단계** (어느 쪽이든 채널 탐색은 여기서 끝낸다):
   - 2 통과, 회수율 `(D_읽기 − D_선형) / (0.296 − D_선형)`이 0.5 이상: 추가 위치 0개 채널이 넓은 채널 이득의 절반 이상을 얻는다. 결과를 정리한다(예산을 맞춘 텍스트 기준선, 시드 반복).
   - 2 통과, 회수율 0.5 미만: 부분 압축으로 적고 정리한다. 용량 확대는 선택지로만 남긴다.
   - 2 실패, 전제 충족: 주의 한 층으로는 지문 위치의 내용을 질문 위치 메시지로 옮기지 못한 것으로 적는다.
   - 2 실패, 전제 미충족: 이 경로는 이 학습 설정으로 시험할 수 없는 것으로 적고 더 시도하지 않는다.
5. **수렴 여부**: 선택 시점이 마지막 시점이면 수렴하지 않은 것으로 적는다.
6. **보고만 하는 것**: 1단계 dev에서 목표 분산의 설명 비율(선형, 읽기, 임베딩 읽기)과 주입 정확도, 1단계에서 고른 Reader 학습률, 선형 변형과 §19 기준 형태의 차이(1단계가 선형에도 득이 됐는지), 9B 자기 상태 이식과의 간격, 2B 혼자 대비, 다른 문항의 메시지.

### 해석할 때 주의

- 1단계의 목표는 9B가 지문을 직접 읽어서 만든 값이다. 학습 때만 쓰고 확인 때 9B는 지문을 보지 않는다. 릿지 단계(§4)와 같은 성격이다.
- 1단계 dev 설명 비율이 선형과 읽기에서 같게 나오면, 과제 손실이 약해서가 아니라 주의 한 층이 2B 상태에서 필요한 것을 뽑지 못한다는 더 직접적인 증거다.
- 모든 변형이 train 20,000문항을 두 번 본다. §19와 직접 비교할 때는 이 차이를 적는다.
- Reader는 학습된 작은 독해 모듈이다(§23 주의와 같다).
- 단일 시드다.

### 하지 않는 것

Reader 여러 층·폭 스윕, 1단계 손실의 위치별 가중, 예산을 맞춘 텍스트 기준선, 시드 반복.

비용 추정(GPU가 비어 있을 때): 1단계 약 1시간(변형 8개, 9B 역전파 없음), 2단계 약 1시간 20분(변형 5개), 확인 5회 약 1시간.

## 27. Phase 1f 실행

§26 설계 그대로다. 설정은 `configs/v1_0/gemma2_comm_1f.yaml`(`comm.phase1f`의 `fit`·`task`, 새 split `test_rest`; 채움 토큰은 `comm.phase1d.filler_text`)이고, 코드는 `src/v1_0/phase1f.py`와 `phase1.py`의 `_finetune(regression=True)`·`oracle_delta`다. 두 단계 모두 dev 평가마다 `checkpoint.pt`를 남기므로 중단되면 같은 명령으로 이어 간다.

```
# 디버그 스모크 (가중치 불필요, CPU)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode ridge --output-dir outputs/v1_0_smoke/p1f/ridge
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1f_fit --ridge-path outputs/v1_0_smoke/p1f/ridge/ridge.pt --output-dir outputs/v1_0_smoke/p1f/fit
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1f --selection outputs/v1_0_smoke/p1f/fit/selection.json --output-dir outputs/v1_0_smoke/p1f/task
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/debug_tiny_comm.yaml --mode phase1 --split fresh --selection outputs/v1_0_smoke/p1f/task/selection_reader.json --output-dir outputs/v1_0_smoke/p1f/fresh_reader

# 실모델 200문항 스모크 (train과 dev를 모두 200문항으로 자른다; 1단계는 train MSE, 2단계는 train NLL과 reader_share, 둘 다 free_gb를 본다)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1f_fit --ridge-path outputs/v1_0/phase1_ridge/ridge.pt --max-examples 200 --output-dir outputs/v1_0/phase1f_fit_smoke
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1f --selection outputs/v1_0/phase1f_fit_smoke/selection.json --max-examples 200 --output-dir outputs/v1_0/phase1f_smoke
# 1단계: 회귀 (변형 8개, 9B 역전파 없음)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1f_fit --ridge-path outputs/v1_0/phase1_ridge/ridge.pt --output-dir outputs/v1_0/phase1f_fit --report-path notes/v1_0/phase1f_fit_dev_report.md
# 2단계: 과제 손실 (1단계 selection.json에서 시작, 변형 5개)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1f --selection outputs/v1_0/phase1f_fit/selection.json --output-dir outputs/v1_0/phase1f --report-path notes/v1_0/phase1f_dev_report.md
# 새 문항 (판정용). 선형은 §19 기준 형태 실행을 참조로 둔다(1단계가 선형에도 득이 됐는지, 보고만)
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1f/selection_linear.json --reference-rows outputs/v1_0/phase1c_fresh_linear/rows.jsonl --output-dir outputs/v1_0/phase1f_fresh_linear --report-path notes/v1_0/phase1f_fresh_linear_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1f/selection_reader.json --reference-rows outputs/v1_0/phase1f_fresh_linear/rows.jsonl --output-dir outputs/v1_0/phase1f_fresh_reader --report-path notes/v1_0/phase1f_fresh_reader_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1 --split fresh --selection outputs/v1_0/phase1f/selection_reader_emb.json --reference-rows outputs/v1_0/phase1f_fresh_reader/rows.jsonl --output-dir outputs/v1_0/phase1f_fresh_reader_emb --report-path notes/v1_0/phase1f_fresh_reader_emb_report.md
# test 나머지 (한 번도 쓰지 않은 문항, 보고만): 선형, 그다음 읽기를 선형과 비교
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1 --split test_rest --selection outputs/v1_0/phase1f/selection_linear.json --output-dir outputs/v1_0/phase1f_testrest_linear --report-path notes/v1_0/phase1f_testrest_linear_report.md
py -3.12 -m src.v1_0.run_comm --config configs/v1_0/gemma2_comm_1f.yaml --mode phase1 --split test_rest --selection outputs/v1_0/phase1f/selection_reader.json --reference-rows outputs/v1_0/phase1f_testrest_linear/rows.jsonl --output-dir outputs/v1_0/phase1f_testrest_reader --report-path notes/v1_0/phase1f_testrest_reader_report.md
```

스모크에서 발산하면 1단계는 `comm.phase1f.fit.reader_learning_rates`의 두 값을, 2단계는 `comm.phase1f.task.reader_learning_rate`(주석 처리돼 있음, 기본값은 `learning_rate`)를 1/3로 둔다. 둘 다 체크포인트 서명에 들어가므로 새 `--output-dir`을 쓴다.

§26 판정과 출력 항목 (`results.json`의 `bootstrap.<이름>.correct`, 따로 적은 것은 예외):

1. 전제(가지 비중 ≥ 10%): `phase1f/results.json`의 `history`에서 `form = reader`, `arm = ctx`이고 `examples_seen`이 `selection`의 읽기 선택 시점과 같은 행의 `reader_share`.
2. 압축(`D_읽기 − D_선형` 하한 > 0): `phase1f_fresh_reader`의 `latent_minus_noctx_minus_reference`.
3. 2B의 계산(`읽기 − 임베딩 읽기` 하한 > 0): `phase1f_fresh_reader_emb`의 `latent_ridge_minus_reference_latent_ridge`는 임베딩 읽기 − 읽기다. **상한 < 0**이면 통과다.
4. 회수율: 분자는 판정 2의 `delta_mean`, 분모는 0.296 − `D_선형`이고 `D_선형`은 `phase1f_fresh_linear`의 `latent_ridge_minus_latent_ridge_noctx`의 `delta_mean`이다.
5. 수렴 여부: `phase1f/results.json`의 `selection[*].examples_seen`이 20,000이면 마지막 시점이다(1단계는 `phase1f_fit/selection.json`의 `examples_seen`).
6. 보고만 하는 것:
   - 1단계 dev 설명 비율·주입 정확도·고른 Reader 학습률: `phase1f_fit/selection.json`의 변형별 `dev_r2`, `accuracy`, `reader_learning_rate`(시점별 값은 `history.csv`의 `dev_r2`, `dev_accuracy`).
   - 선형 − §19 기준 형태: `phase1f_fresh_linear`의 `latent_ridge_minus_reference_latent_ridge`(잠재끼리)와 `latent_minus_noctx_minus_reference`(D끼리).
   - 9B 자기 상태 이식과의 간격 `oracle_minus_latent_ridge`, 2B 혼자 대비 `latent_ridge_minus_sender_alone`, 다른 문항의 메시지 `latent_ridge_shuffled_minus_floor`.
   - test 나머지: `phase1f_testrest_reader`의 `latent_minus_noctx_minus_reference`, 각 실행의 `latent_ridge_minus_latent_ridge_noctx`.

구현에서 정한 것:

- 1단계 목표 `y`는 `oracle_delta`(9B 20층 질문 위치의 지문을 읽은 상태 − 질문만 읽은 상태, float32)로, `oracle` 조건이 주입하는 값·릿지 목표와 같은 함수에서 나온다. 문항당 손실은 `delta − y`의 제곱을 위치·차원에 대해 평균한 값이다.
- 1단계 dev 평균제곱오차는 dev 전체 위치·차원에 대해 모은(pooled) 평균이다. 설명 비율은 `1 − SSE/SST`이고, SST는 dev 전체 위치에서 `y`의 차원별 평균을 뺀 제곱합이다(위치·차원을 모두 모아 한 숫자).
- 1단계에서 Reader 학습률은 변형의 `learning_rate`(기록상 `history`의 `learning_rate` 열)이고, W·b는 언제나 `fit.learning_rate`다. 선형 변형의 `learning_rate`는 W·b의 학습률이다. 선택은 (dev MSE, 시점, Reader 학습률) 순으로 가장 작은 것이므로 "학습률별 최저 시점 → 학습률 중 더 낮은 쪽, 같으면 작은 학습률"과 같다(dev MSE가 정확히 같을 때만 순서가 다를 수 있다).
- 1단계 평가에서도 9B에 주입한 dev 정확도·NLL과 `reader_share`를 남긴다. 2단계 보고서와 `history`의 0문항 행이 1단계 결과(선택된 사상의 dev NLL·정확도)다.
- 1단계 키: `linear@10,20,1f-fit-lr…-n…`, `linear_control@…`, `reader@…`, `reader_emb@…`, `reader_control@…`. 2단계 키는 `1f-lr…-n…`. 선택 파일 `selection_linear.json`(ctx 선형, noctx 선형 대조), `selection_reader.json`·`selection_reader_emb.json`(noctx 읽기 대조)는 기존 확인 경로가 그대로 읽는다.
- `test_rest`는 `{continues: test}`다. test 순열에서 test 1,000문항(길이 제한 통과분) 다음부터 길이 제한을 통과한 나머지 전부이며 test와 겹치지 않는다.

## 28. Phase 1f 결과 (2026-11-17)

보고서는 `phase1f_fit_dev_report.md`(1단계), `phase1f_dev_report.md`(2단계), `phase1f_fresh_{linear,reader,reader_emb}_report.md`(판정용), `phase1f_testrest_{linear,reader}_report.md`(보고만)다. 스모크 두 번에서 발산이 없어 설정을 바꾸지 않았다. 1단계 63분, 2단계 약 65분(8,500문항에서 컴퓨터 재시작으로 끊겨 8,000문항 체크포인트부터 이어 갔다), 확인 5회 약 53분이 걸렸다.

1단계 (회귀, dev 500문항). R²는 9B 20층 질문 위치에서 (지문을 읽었을 때 − 안 읽었을 때) 변화를 메시지가 설명하는 비율이다.

| 변형 | R² 시작 | R² 선택 시점 | 선택 |
|---|---|---|---|
| 선형 | 0.812 | 0.815 | 20,000문항 |
| 읽기 | 0.812 | 0.833 | 20,000문항, Reader 학습률 1e-4 |
| 임베딩 읽기 | 0.812 | 0.832 | 20,000문항, 1e-4 |
| 선형 대조 | 0.820 | 0.822 | 20,000문항 |
| 읽기 대조 | 0.820 | 0.825 | 20,000문항, 1e-4 |

릿지 해만으로 R²가 0.81이고 지문을 안 읽은 대조도 0.82다. 회귀 목표의 대부분은 지문과 무관한 공통 성분이다(스모크에서 먼저 보였다). Reader 가지 비중은 1단계 끝에 약 29%였다.

2단계 dev 선택: 선형 20,000문항(dev NLL 0.6039, 정확도 0.774), 선형 대조 20,000문항(0.9664, 0.572), 읽기 20,000문항(0.5884, 0.758), 임베딩 읽기 20,000문항(0.6025, 0.772), 읽기 대조 18,000문항(0.9717, 0.576). 2단계 시작 시 읽기는 선형보다 dev NLL이 0.008 낮았다(0.8813 대 0.8890).

새 문항 922개 (판정용):

| 조건 | 선형 | 읽기 | 임베딩 읽기 |
|---|---|---|---|
| 잠재 메시지 | 0.765 | 0.769 | 0.759 |
| 대조 | 0.591 | 0.606 | 0.606 |
| D = 잠재 − 대조 | 0.174 [0.144, 0.205] | 0.163 [0.129, 0.196] | 0.153 [0.121, 0.188] |

§26 판정:

1. 전제: 충족. 2단계 선택 시점(20,000문항)에서 읽기의 Reader 가지 비중은 15.2%다.
2. 압축: 미충족. `D_읽기 − D_선형` = −0.011 [−0.041, +0.015].
3. 2B의 계산: 미충족. 읽기 − 임베딩 읽기 = +0.010 [−0.004, +0.024].
4. 다음 단계: "2 실패, 전제 충족"이다. 주의 한 층으로는 지문 위치의 내용을 질문 위치 메시지로 옮기지 못한 것으로 적는다. 사전에 정한 대로 채널 탐색은 여기서 끝낸다.
5. 수렴 여부: 선형, 읽기, 임베딩 읽기는 마지막 시점이 선택돼 수렴하지 않았다. 읽기 대조는 18,000문항이다.
6. 보고만 하는 것:
   - 1단계가 선형에 득이 됐는가: 아니다. 선형 − §19 기준 형태: 잠재 −0.007 [−0.018, +0.005], D −0.009 [−0.036, +0.021].
   - 선형: 9B 자기 상태 이식 − 잠재 +0.095 [+0.069, +0.124], 잠재 − 2B 혼자 +0.155 [+0.120, +0.188], 다른 문항의 메시지 − 메시지 없음 −0.097 [−0.138, −0.056].
   - 읽기: 9B 자기 상태 이식 − 잠재 +0.091 [+0.065, +0.118], 잠재 − 2B 혼자 +0.159 [+0.126, +0.192].
   - 한 번도 쓰지 않은 test 나머지 403문항: 선형 0.744(대조 0.571), 읽기 0.744(대조 0.568), `D_읽기 − D_선형` = +0.002 [−0.045, +0.045]. 새 문항과 같은 결론이다.

읽는 법: 회귀로 먼저 키운 Reader는 과제 손실 학습 뒤에도 메시지 크기의 15%를 차지했지만 지문 고유 전달을 늘리지 못했다. §25의 "가지가 자라지 않았다"는 설명은 이번에는 해당하지 않는다. 1단계에서 Reader가 회귀 목표를 선형보다 조금 더 설명했지만(R² +0.018) 그 몫은 임베딩만 읽어도 거의 같았고(0.832), 과제 성능으로 이어지지 않았다.

## 29. v1.0 정리 (2026-11-17)

2B가 지문을 읽고 9B가 질문만 읽는 RACE-middle 4지선다에서, 2B 내부 상태를 9B 내부 상태로 옮기는 채널을 여섯 단계에 걸쳐 시험했다. 지문 고유 전달 D는 같은 예산으로 학습한 대조군(지문을 읽지 않은 2B의 메시지)과의 정확도 차이다.

| 단계 | 채널 | 9B 추가 위치 | 정확도 | D |
|---|---|---|---|---|
| 1a | 질문 위치, 릿지 | 0 | 0.653 (test) | 0.128 |
| 1b 연장 | 질문 위치, 과제 손실 20,000문항 | 0 | 0.772 (test) | 0.176 |
| 1c | 여러 층 입력·비선형 | 0 | 0.79·0.77 | +0.023·−0.001 (기준 대비) |
| 1d | 지문 위치 상태 교체 | 지문 길이 | 0.897 | 0.296 |
| 1d | 위와 같으나 2B 입력 임베딩 | 지문 길이 | 0.869 | 0.268 |
| 1e·1f | 질문 위치 + 지문 위치 읽기 모듈 | 0 | 0.766·0.769 | 0.174·0.163 |

(1c 이후는 새 문항 922개.)

결론:

1. 토큰 없이 2B의 내부 상태만으로 9B에 지문 내용이 전달된다. 같은 예산의 대조군보다 정확도가 0.17~0.18 높고, 2B 혼자 답하는 것보다 0.15~0.16, 2B가 쓴 근거 문장을 텍스트로 받는 것보다 0.14 높다. 받는 쪽은 추가 위치 0개, 보내는 쪽은 생성 토큰 0개다.
2. 추가 위치 0개 채널의 전달은 0.18 근처에서 멈췄다. 학습량, 사상의 형태, 송신 층 추가, 지문 위치를 골라 읽는 주의 모듈(초기화를 바꾼 재시험 포함) 어느 것도 이 값을 구간 밖으로 움직이지 못했다.
3. 지문 위치 상태를 그대로 넘기면 전달이 0.30으로 늘지만, 9B가 지문 길이만큼의 위치를 처리하므로 텍스트로 지문을 주는 것과 비용이 같고, 그 이득의 약 90%는 2B가 한 층도 계산하지 않은 토큰 임베딩으로도 나온다.
4. 따라서 이 설정에서 "토큰 없는 소통"이 텍스트보다 나은 지점은 추가 위치 0개 채널이고, 그 채널의 한계는 채널 형태가 아니라 2B가 질문 위치에 모으는 내용에 있다. 9B 자기 상태 이식(0.860)과의 간격 약 0.09는 남아 있다.

한계: 단일 시드, 단일 데이터셋(RACE-middle), 한 모델 쌍(Gemma-2 2B→9B), 4비트 양자화, 학습률 스윕 없음. 새 문항 922개는 판정에 네 번 썼다(선택에는 쓰지 않음). test 1,000문항은 다섯 번 이상 참고용으로 썼다. 예산을 맞춘 텍스트 기준선(텍스트 메시지 쪽도 학습)과 반대 방향(9B→2B)은 시험하지 않았다.
