# NanoVLA
SmolVLA(450M)에 NanoVLA 논문 아이디어를 적용해 경량화한 모델.

## 변경 사항
- SmolLM2(204M) → BERT-base(112M) 교체
- Action Expert: 96M → 24M (레이어 16→8, hidden 0.75→0.5)
- Late fusion + 언어 캐싱 구조 적용

## 스펙
| | SmolVLA | NanoVLA |
|--|---------|---------|
| 파라미터 | 450M | 284M |
| 추론 VRAM | ~6GB | ~1.4GB |
| 언어 모델 | SmolLM2 | BERT-base |
| Action Expert | 96M | 24M |

## 베이스
- [NanoVLA 논문](https://arxiv.org/abs/2510.25122)
- [LeRobot](https://github.com/huggingface/lerobot)
