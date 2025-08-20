"""
Streamlit app: Generate multiple choice questions based on lesson content using Google's Gemini
"""

import os
import re
import json
import textwrap
from typing import Generator

import pandas as pd
import streamlit as st

try:
    import google.generativeai as genai
except Exception as e:
    genai = None

# Streamlit Cloud secrets-ээс API key авах
if 'GOOGLE_API_KEY' in st.secrets:
    os.environ['GOOGLE_API_KEY'] = st.secrets['GOOGLE_API_KEY']
    DEFAULT_API_KEY = st.secrets['GOOGLE_API_KEY']
else:
    DEFAULT_API_KEY = ""

# ------------------------------
# Streamlit Page Config
# ------------------------------
st.set_page_config(
    page_title="Ээлжит хичээлийн асуулт тест үүсгэгч",
    page_icon="📚",
    layout="centered",
)

st.title("📚 Ээлжит хичээлийн асуулт тест үүсгэгч")
st.caption(
    "Хичээл, сэдвээ сонгоод ээлжит хичээлийн агуулга бичнэ үү. "
    "Мульти сонголттой бодлогууд автоматаар үүсгэгдэнэ. Google Gemini-г ашигладаг."
)

# ------------------------------
# Subject and subtopic definitions
# ------------------------------
PHYSICS_SUBTOPICS = {
    "Механик": ["Кинематик", "Динамик", "Статик", "Гравитаци", "Хөдөлгөөний хадгалалтын хууль", "Хүчний момент"],
    "Термодинамик": ["Хийн хууль", "Дулаан дамжуулалт", "Дулааны машин", "Энтропи", "Термодинамикийн хууль"],
    "Цахилгаан ба Соронз": ["Цахилгаан орон", "Цахилгаан гүйдэл", "Соронзон орон", "Цахилгаан соронзон индукц", "RC ба RL хэлхээ"],
    "Долгион ба Оптик": ["Долгионы шинж чанар", "Гэрлийн огилт", "Гэрлийн интерференц", "Гэрлийн туялзуур", "Хазайлт"],
    "Орчин үеийн физик": ["Квант механик", "Харьцангуй онол", "Атомын физик", "Цөмийн физик", "Элементар бөөмс"]
}

MATH_SUBTOPICS = {
    "Алгебр": ["Тэгшитгэл бодох", "Тэнцэтгэл биш", "Олон гишүүнт", "Комплекс тоо", "Матриц, тодорхойлогч"],
    "Геометр": ["Гурвалжин", "Дөрвөлжин", "Тойрог", "Геометр трансформац", "Стереометр"],
    "Тригонометр": ["Тригонометр функц", "Тригонометр тэгшитгэл", "Тригонометр тэнцэтгэл биш", "Инверс тригонометр функц"],
    "Математик анализ": ["Уламжлал", "Интеграл", "Дифференциал тэгшитгэл", "Функцийн судалгаа", "Ряд"],
    "Магадлал ба Статистик": ["Комбинаторик", "Магадлалын онол", "Санамсаргүй хэмжигдэхүүн", "Статистик дүн анализ", "Регрессийн анализ"]
}

CHEMISTRY_SUBTOPICS = {
    "Бодисын бүтэц": ["Атомын бүтэц", "Химийн холбоо", "Молекулын геометр", "Кристал бүтэц", "Изомери"],
    "Химийн урвал": ["Урвалын төрөл", "Стехиометр", "Химийн тэнцвэр", "Урвалын хурд", "Катализ"],
    "Органик хими": ["Нүүрсустөрөгч", "Функциональ бүлгүүд", "Биомолекулууд", "Полимер", "Эмийн бодисууд"],
    "Химийн термодинамик": ["Энтальпи", "Энтропи", "Чөлөөт энерги", "Уусмалын хими", "Хийн хууль"],
    "Аналитик хими": ["Химийн шинжилгээ", "pH ба хүчиллэг шүлтлэг", "Хроматографи", "Спектроскопи", "Электрод потенциал"]
}

BIOLOGY_SUBTOPICS = {
    "Эс биологи": ["Эсийн бүтэц", "Эсийн хуваагдал", "ДНХ ба РНХ", "Уураг синтез", "Эсийн энерги"],
    "Генетик": ["Менделийн хууль", "ДНХ технологи", "Генийн илрэл", "Мутаци", "Хүний геном"],
    "Эволюци": ["Эволюцийн онол", "Байгалийн шалгарал", "Төрөл зүйл үүсэл", "Хүн европт", "Филогенетик"],
    "Экологи": ["Экосистем", "Хүн ба байгаль", "Хамгаалалт биологи", "Хүнсний сүлжээ", "Экологийн бодлого"],
    "Анатоми ба физиологи": ["Ялгадас тогтолцоо", "Зүрх судасны тогтолцоо", "Мэдрэлийн тогтолцоо", "Дархлааны тогтолцоо", "Гормон"]
}

HISTORY_SUBTOPICS = {
    "Эртний түүх": ["Эртний соёл иргэншил", "Монголын эртний түүх", "Хүннү гүрэн", "Степүдийн соёл иргэншил", "Дорно дахины эртний түүх"],
    "Дундад зууны түүх": ["Монголын эзэнт гүрэн", "Европын дундад зууны түүх", "Христийн шашин", "Исламын түүх", "Хятадын дундад зууны түүх"],
    "Шинэ үеийн түүх": ["Эзэнт гүрнүүд", "Промышлен хувьсгал", "Монголын шинэ үеийн түүх", "Америкийн хувьсгал", "Францын хувьсгал"],
    "Орчин үеийн түүх": ["Дэлхийн нэгдүгээр дайн", "Дэлхийн хоёрдугаар дайн", "Хүйтэн дайн", "Монголын социализм", "Шинэчлэл ба ардчилал"],
    "Монголын түүх": ["Нүүдэлчдийн түүх", "Чингис хаан ба Монголын эзэнт гүрэн", "Манж ноёрхол", "Социалист Монгол", "Ардчилсан Монгол"]
}

# ------------------------------
# Sidebar: API Key & Settings
# ------------------------------
with st.sidebar:
    st.header("Тохиргоо")

    # API key оруулах (secrets байхгүй бол)
    api_key = st.text_input(
        "Google API Key",
        type="password",
        value=DEFAULT_API_KEY,
        help=(
            "Хэрэв secrets-ээр тохируулаагүй бол энд API key оруулна уу. "
            "Энэ түлхүүр зөвхөн таны session-д хадгалагдана."
        ),
    )

    # Subject selection
    subject = st.selectbox(
        "Хичээл",
        ["Физик", "Математик", "Хими", "Биологи", "Түүх"],
        index=0,
        help="Хичээлээ сонгоно уу"
    )
    
    # Subtopic selection based on subject
    if subject == "Физик":
        main_topic = st.selectbox(
            "Гол сэдэв",
            list(PHYSICS_SUBTOPICS.keys()),
            index=0
        )
        subtopic = st.selectbox(
            "Дэд сэдэв",
            PHYSICS_SUBTOPICS[main_topic],
            index=0
        )
    elif subject == "Математик":
        main_topic = st.selectbox(
            "Гол сэдэв",
            list(MATH_SUBTOPICS.keys()),
            index=0
        )
        subtopic = st.selectbox(
            "Дэд сэдэв",
            MATH_SUBTOPICS[main_topic],
            index=0
        )
    elif subject == "Хими":
        main_topic = st.selectbox(
            "Гол сэдэв",
            list(CHEMISTRY_SUBTOPICS.keys()),
            index=0
        )
        subtopic = st.selectbox(
            "Дэд сэдэв",
            CHEMISTRY_SUBTOPICS[main_topic],
            index=0
        )
    elif subject == "Биологи":
        main_topic = st.selectbox(
            "Гол сэдэв",
            list(BIOLOGY_SUBTOPICS.keys()),
            index=0
        )
        subtopic = st.selectbox(
            "Дэд сэдэв",
            BIOLOGY_SUBTOPICS[main_topic],
            index=0
        )
    else:  # Түүх
        main_topic = st.selectbox(
            "Гол сэдэв",
            list(HISTORY_SUBTOPICS.keys()),
            index=0
        )
        subtopic = st.selectbox(
            "Дэд сэдэв",
            HISTORY_SUBTOPICS[main_topic],
            index=0
        )

    model_name = st.selectbox(
        "Gemini загвар",
        [
            "gemini-1.5-flash",
            "gemini-1.5-pro",
        ],
        index=0,
        help=(
            "flash нь хурдан бөгөөд бага өртөгтэй, pro нь илүү чадвартай боловч удаан/үнэтэй байж болно."
        ),
    )

    temperature = st.slider(
        "Хүндрэлийн зэрэг", 0.0, 1.0, 0.7, 0.05,
        help="Ихсэх тусам төрөлжилт нэмэгдэнэ."
    )

    num_questions = st.number_input(
        "Бодлогын тоо", 
        min_value=1, 
        max_value=20, 
        value=5,
        help="Үүсгэх мульти сонголттой бодлогын тоо"
    )

    num_options = st.number_input(
        "Сонголтын тоо", 
        min_value=2, 
        max_value=6, 
        value=4,
        help="Бодлого бүрт өгөх сонголтын тоо"
    )

    st.markdown("---")
    st.subheader("Жишээ хичээлийн агуулга")
    
    # Example lesson content based on subject and subtopic
    if subject == "Физик":
        if main_topic == "Механик":
            if subtopic == "Кинематик":
                example_content = "Кинематик нь биетүүдийн хөдөлгөөнийг шалтгаан, нөлөөгүйгээр судалдаг. Хурд, хурдатгал, шилжилт, цаг хугацааны хоорондын хамаарал. Жишээ нь: Нэг жигд хурдатгалт хөдөлгөөний томьёо: v = v₀ + at, s = v₀t + ½at², v² = v₀² + 2as."
            elif subtopic == "Динамик":
                example_content = "Динамик нь хүчний нөлөөгөөр биетүүдийн хөдөлгөөнийг судалдаг. Ньютоны хөдөлгөөний хуулиуд: 1. Инерцийн хууль, 2. F = ma, 3. Үйлчлэл-хариу үйлчлэлийн хууль. Жишээ нь: 2кг масстай биед 10N хүч үйлчлэхэд 5м/с² хурдатгалтай хөдөлнө."
        elif main_topic == "Цахилгаан ба Соронз":
            example_content = "Цахилгаан орон нь цахилгаан цэнэгтэй биетүүдийн үүсгэх орон юм. Кулоны хууль: F = k(q₁q₂)/r². Цахилгаан оронгийн хүч чадал: E = F/q. Цахилгаан потенциал: V = kq/r."
    elif subject == "Математик":
        if main_topic == "Алгебр":
            example_content = "Квадрат тэгшитгэл: ax² + bx + c = 0. Ялгаварлагч: D = b² - 4ac. Хэрэв D > 0 бол 2 бодит язгуур, D = 0 бол 1 бодит язгуур, D < 0 бол бодит язгуургүй. Язгуурын томьёо: x = (-b ± √D)/2a."
        elif main_topic == "Геометр":
            example_content = "Пифагорын теорем: Тэгш өнцөгт гурвалжинд гипотенузын квадрат нь катетуудын квадратуудын нийлбэртэй тэнцүү: a² + b² = c². Гурвалжны талбай: S = ½ab (тэгш өнцөгт), S = ½absinC (дурын гурвалжин)."
    elif subject == "Хими":
        example_content = "Атомын бүтэц: Протон (нэгж эерэг цэнэг), нейтрон (цэнэггүй), электрон (нэгж сөрөг цэнэг). Атомын дугаар нь протоны тоог, массын тоо нь протон+нейтроны тоог илэрхийлнэ. Изотопууд нь ижил протоны тоо, өөр нейтроны тоотой атомууд юм."
    elif subject == "Биологи":
        example_content = "Эсийн бүтэц: Эс бүр мембран, цитоплазм, ДНХ-г агуулна. Эукариот эсүүд цөмтэй, прокариот эсүүд цөмгүй. Эсүүд митохондри, эндоплазмын тор, Гольжийн аппарат, рибосом зэрэг эрхтнүүдтэй."
    else:  # Түүх
        example_content = "Монголын эзэнт гүрэн: 1206 онд Чингис хаан их Монгол Улсыг байгуулсан. Тэдний цэргийн амжилтын гол нууц нь морин цэрэг, сайн зохион байгуулалт, шинэ технологид нээлттэй байдал байв. Гүрэн нь Ази, Европын их хэсгийг хамарч байв."
    
    if st.button("Жишээгээр дүүргэх"):
        st.session_state["lesson_content"] = example_content

# ------------------------------
# Main Input
# ------------------------------
lesson_content = st.text_area(
    f"{subject} хичээлийн агуулга оруулах ({main_topic} - {subtopic})",
    key="lesson_content",
    height=200,
    placeholder=example_content,
    help="Энэ хичээлээс үүсгэх мульти сонголттой бодлогын үндэс болно"
)

st.info(
    "Доорх товчийг дармагц, хичээлийн агуулгад үндэслэн олон сонголттой тест үүсгэж, "
    "Google Forms-д оруулахад зориулсан Excel файл гаргана."
)

# ------------------------------
# Helpers
# ------------------------------
SYSTEM_HINT = """
Та бол {subject} багш.
Хэрэглэгчийн өгсөн хичээлийн агуулгад үндэслэн мульти сонголттой бодлогууд зохионо.
Бодлогууд нь хичээлийн агуулгатай нягт холбоотой, логик, ойлгомжтой байх ёстой.
""".strip()

def build_prompt(lesson_content: str, n: int = 5, options_count: int = 4) -> str:
    subject_hint = SYSTEM_HINT.format(subject=subject)
    
    base = f"""
{subject_hint}

СЭДЭВ: {main_topic} - {subtopic}

Хичээлийн агуулга:\n\n{lesson_content}\n\n
ҮҮСГЭХ ДААЛГАВАР:
- Дээрх хичээлийн агуулгад үндэслэн **{n}** олон сонголттой тест зохионо.
- Асуулт бүрт яг {options_count} сонголт өгөх.
- Зөв хариултыг нэг сонголтод оруулах.
- Бодлогууд нь хичээлийн гол ойлголт, томьёо, үзэгдлүүдийг багтаасан байх.
- Асуулт бүр: 1-2 өгүүлбэр, ойлгомжтой, нэг утгатай байг.
- {subject} хичээлийн стандарт нэгж, тэмдэглэгээг ашигла.
""".strip()

    base += textwrap.dedent(
        f"""
\n\nГАРГАЛТЫН ХЭЛБЭР:
- JSON форматаар гаргах.
- Дараах бүтэцтэй байх:

[
  {{
    "question": "Бодлогын текст",
    "options": ["сонголт 1", "сонголт 2", "сонголт 3", "сонголт 4"],
    "correct_answer": "зөв сонголтын текст"
  }},
  ...
]

- Монгол хэлээр бич.
- ЗӨВХӨН JSON объект буцаахад анхаар. Ямар нэгэн нэмэлт текст бичихгүй.
"""
    )

    return base


def stream_gemini_text(prompt: str, model_name: str, temperature: float) -> Generator[str, None, None]:
    """Yield plain text chunks from a streaming Gemini response."""
    global genai
    if genai is None:
        yield "⚠️ google-generativeai сан суусан эсэхийг шалгана уу: `pip install google-generativeai`\n"
        return

    key = os.getenv("GOOGLE_API_KEY") or api_key
    if not key:
        yield "⚠️ API түлхүүр оруулаагүй байна. Sidebar-аас GOOGLE_API_KEY оруулна уу.\n"
        return

    genai.configure(api_key=key)

    generation_config = {
        "temperature": float(temperature),
        "max_output_tokens": 4096,
    }

    model = genai.GenerativeModel(model_name)
    try:
        response = model.generate_content(
            prompt,
            stream=True,
            generation_config=generation_config,
        )
        collected = []
        for chunk in response:
            if getattr(chunk, "text", None):
                collected.append(chunk.text)
                yield chunk.text
        st.session_state["last_generated"] = "".join(collected)
    except Exception as e:
        yield f"\n\n❌ Алдаа: {e}"


# ------------------------------
# Action Button
# ------------------------------
col1, col2 = st.columns([1, 2])
with col1:
    generate = st.button("Асуулт тест үүсгэх", type="primary", use_container_width=True)
with col2:
    clear = st.button("🧹 Арилгах", use_container_width=True)

if clear:
    st.session_state["lesson_content"] = ""
    st.session_state["last_generated"] = ""

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

# ------------------------------
# Generation
# ------------------------------
if generate:
    if not lesson_content or lesson_content.strip() == "":
        st.warning("Хичээлийн агуулгаа эхлээд бичнэ үү.")
    else:
        st.subheader(f"Үүсгэсэн {subject} бодлогууд ({main_topic} - {subtopic})")
        prompt = build_prompt(lesson_content, n=num_questions, options_count=num_options)
        
        # Display the raw response
        with st.expander("Gemini-ийн хариу (JSON форматаар)"):
            response_text = st.write_stream(
                stream_gemini_text(prompt, model_name=model_name, temperature=temperature)
            )
        
        # Try to parse the JSON response
        if "last_generated" in st.session_state and st.session_state["last_generated"]:
            try:
                # Extract JSON from the response (in case there's extra text)
                json_match = re.search(r'\[\s*\{.*\}\s*\]', st.session_state["last_generated"], re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    questions = json.loads(json_str)
                    
                    # Create DataFrame for Excel export
                    df_data = []
                    for i, q in enumerate(questions, 1):
                        df_data.append({
                            "Асуулт": q.get("question", ""),
                            "Сонголт A": q.get("options", [""] * num_options)[0] if len(q.get("options", [])) > 0 else "",
                            "Сонголт B": q.get("options", [""] * num_options)[1] if len(q.get("options", [])) > 1 else "",
                            "Сонголт C": q.get("options", [""] * num_options)[2] if len(q.get("options", [])) > 2 else "",
                            "Сонголт D": q.get("options", [""] * num_options)[3] if len(q.get("options", [])) > 3 else "",
                            "Сонголт E": q.get("options", [""] * num_options)[4] if len(q.get("options", [])) > 4 else "",
                            "Сонголт F": q.get("options", [""] * num_options)[5] if len(q.get("options", [])) > 5 else "",
                            "Зөв хариулт": q.get("correct_answer", "")
                        })
                    
                    df = pd.DataFrame(df_data)
                    
                    # Display the questions in a nice format
                    for i, q in enumerate(questions, 1):
                        st.markdown(f"**{i}. {q.get('question', '')}**")
                        options = q.get('options', [])
                        for j, option in enumerate(options):
                            st.markdown(f"   {chr(65+j)}. {option}")
                        st.markdown(f"   **Зөв хариулт:** {q.get('correct_answer', '')}")
                        st.markdown("---")
                    
                    # Create Excel file for download
                    excel_buffer = pd.ExcelWriter("multiple_choice_questions.xlsx", engine='openpyxl')
                    df.to_excel(excel_buffer, index=False, sheet_name='Асуултууд')
                    excel_buffer.close()
                    
                    with open("multiple_choice_questions.xlsx", "rb") as f:
                        excel_data = f.read()
                    
                    st.download_button(
                        label="⬇️ Excel файл татах (Google Forms-д оруулах)",
                        data=excel_data,
                        file_name="multiple_choice_questions.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
                else:
                    st.error("JSON форматтай хариу ирсэнгүй. Дахин оролдоно уу.")
            except Exception as e:
                st.error(f"JSON задлахад алдаа гарлаа: {e}")
                st.text("Gemini-ийн бүрэн хариу:")
                st.text(st.session_state["last_generated"])

# ------------------------------
# Footer / Tips
# ------------------------------
st.markdown(
    """
---
**Зөвлөмжүүд**
- Хичээлийн агуулгыг тодорхой, бүрэн бичих тусам чанартай бодлогууд гарна.
- Төстэй биш бодлогууд гарвал Асуултын хүндрэл-г багасгаж (0.3–0.6) туршаад үзээрэй.
- Google Forms-д оруулахдаа Excel файлыг ашиглана уу.
"""
)