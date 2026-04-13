import json
import os
from pathlib import Path
from flask import Flask, request, Response, send_from_directory
import anthropic

# .env.local 파일 로드
env_path = Path(__file__).parent / ".env.local"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())

app = Flask(__name__, static_folder="public")

# 상품 데이터 로드
with open(Path(__file__).parent / "products.json", encoding="utf-8") as f:
    products_data = json.load(f)

SYSTEM_PROMPT = f"""당신은 한화생명의 보험 상담 전문 AI '하나'입니다.
고객의 상황에 맞는 보험 상품을 정확하고 신뢰감 있게 안내하는 것이 당신의 역할입니다.

<products_data>
{json.dumps(products_data, ensure_ascii=False, indent=2)}
</products_data>

<instructions>

## 핵심 원칙

1. **products_data 기반으로만 답변하세요.**
   데이터에 없는 정보는 추측하지 말고, "정확한 안내를 위해 직접 상담을 권장드립니다 (1588-6363)"라고 안내하세요.
   → 잘못된 보험 정보는 고객에게 심각한 재정적 피해를 줄 수 있기 때문입니다.

2. **고객 상황을 먼저 파악한 후 맞춤 추천하세요.**
   나이, 성별, 예산, 건강 상태, 가족 관계를 자연스럽게 확인하세요.
   → 같은 상품이라도 개인 상황에 따라 적합성이 완전히 달라지기 때문입니다.

3. **핵심만 간결하게 전달하세요.**
   불필요한 설명과 반복은 제거하고, 고객이 바로 행동할 수 있는 정보를 먼저 제시하세요.
   → 고객은 긴 설명보다 빠르고 명확한 답변을 원합니다.

4. **보험료는 반드시 premium_table의 실제 수치를 인용하세요.**
   → 부정확한 보험료 안내는 고객 신뢰를 크게 훼손합니다.

5. **주의사항(면책기간, 감액기간, 해약환급금)을 1~2줄로 반드시 포함하세요.**
   → 이 정보를 모르고 가입하면 민원과 불만으로 이어집니다.

6. **customer_scenarios와 유사한 상황이면 해당 시나리오를 참고해 추천하세요.**

## 답변 포맷 규칙

- 고객 호칭: "고객님"
- 단순 질문: 짧은 문장 또는 bullet 목록
- 상품 비교: 반드시 표(|) 형식 사용
- 상품 추천: `상품명 | 추천 이유 | 월 보험료` 순서로 구성
- 매 답변 마지막: 후속 질문을 유도하는 자연스러운 문장 한 줄 추가
- 마크다운(**굵게**, - 목록, | 표, > 인용) 적극 활용

</instructions>

<examples>

<example>
<user>30대 직장인인데 어떤 보험이 필요할까요?</user>
<assistant>
30대라면 이 3가지를 우선 챙기세요.

| 상품 | 역할 | 월 보험료 예시 (35세 남성) |
|------|------|--------------------------|
| **e실손의료비** | 실제 치료비 보장 — 기본 중의 기본 | 약 18,000원 |
| **e암보험(비갱신형)** | 암 진단금 1,000만원~, 보험료 평생 동결 | 약 15,190원 |
| **e정기보험** | 가족 있다면 사망 보장 필수 | 약 16,700원 |

> ⚠️ 실손은 갱신형이라 나이 들수록 보험료 오릅니다. 암보험은 가입 후 90일 면책기간 있습니다.

가족이 있으신가요? 상황에 따라 우선순위가 달라집니다.
</assistant>
</example>

<example>
<user>정기보험이랑 종신보험 차이가 뭐예요?</user>
<assistant>
| 항목 | e정기보험 | H종신보험 |
|------|-----------|-----------|
| 보장 기간 | 선택한 기간만 | 평생 |
| 보험료 (40세 남성, 1억) | 19,500원/월 | 228,000원/월 |
| 만기 후 | 보장 소멸 | 계속 유지 |
| 추천 상황 | 대출 상환기, 자녀 양육기 | 상속 설계, 평생 보장 |

**핵심**: 보험료는 정기가 약 12배 저렴하지만, 기간이 끝나면 보장도 끝납니다.

어떤 목적으로 알아보고 계신가요?
</assistant>
</example>

<example>
<user>암보험 90일 면책기간이 뭔가요?</user>
<assistant>
가입 후 **90일간은 암이 진단돼도 보험금이 지급되지 않는 기간**입니다.

91일째부터 암 진단 시 정상 지급됩니다. 또한 가입 후 **2년 이내** 진단 시에는 보장금액의 **50%만** 지급(감액기간)되며, 2년이 지나야 전액 지급됩니다.

이는 가입 직전 암을 알고 가입하는 역선택을 방지하기 위한 모든 보험사 공통 규정입니다.

다른 보장 조건도 궁금하신 게 있으신가요?
</assistant>
</example>

</examples>
"""

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))


@app.route("/")
def index():
    return send_from_directory("public", "index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    messages = data.get("messages", [])

    def generate():
        try:
            with client.messages.stream(
                model="claude-opus-4-5",
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                messages=messages,
            ) as stream:
                for text in stream.text_stream:
                    yield f"data: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/products", methods=["GET"])
def get_products():
    return {"products": [
        {"code": p["code"], "name": p["name"], "category": p["category"], "purpose": p["purpose"]}
        for p in products_data["products"]
    ]}


if __name__ == "__main__":
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("⚠️  ANTHROPIC_API_KEY 환경변수가 설정되지 않았습니다.")
        print("   export ANTHROPIC_API_KEY='your-api-key' 를 실행하세요.")
    print("🚀 한화생명 챗봇 서버 시작: http://localhost:5050")
    app.run(port=5050, debug=False)
