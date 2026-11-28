import streamlit as st
from PIL import Image
import numpy as np
import os, tempfile

st.set_page_config(page_title="Tomato AI", page_icon="🍅", layout="wide")
st.markdown("""
<style>
.main {background:#f7faf7}
h1 {color:#176b3a}
.stButton>button {background:#176b3a;color:white;border-radius:10px}
</style>
""", unsafe_allow_html=True)

st.title("🍅 Tomato AI")
st.subheader("نظام ذكي لاكتشاف ثمار الطماطم وتصنيف النضج وعدّ الثمار")
st.info("يعتمد هذا النموذج على YOLO26 للكشف ومصنّف منفصل لتقدير النضج. يلزم اتصال الإنترنت أول مرة لتنزيل أوزان النموذج.")

@st.cache_resource(show_spinner="جارٍ تحميل نموذج الذكاء الاصطناعي...")
def load_models():
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    det_path = hf_hub_download("ParsaVictor/tomato-ripeness-yolo26", "weights/detector_yolo26s_best.pt")
    cls_path = hf_hub_download("ParsaVictor/tomato-ripeness-yolo26", "weights/ripeness_yolo26s-cls_best.pt")
    return YOLO(det_path), YOLO(cls_path)

source = st.radio("اختر مصدر الصورة", ["رفع صورة", "الكاميرا"], horizontal=True)
file = st.camera_input("التقط صورة للطماطم") if source == "الكاميرا" else st.file_uploader("ارفع صورة من هاتفك", type=["jpg","jpeg","png"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="الصورة المدخلة", use_container_width=True)
    if st.button("🔍 ابدأ الكشف والتحليل", use_container_width=True):
        try:
            detector, classifier = load_models()
            arr = np.array(image)
            result = detector.predict(arr, conf=0.25, verbose=False)[0]
            names = {0:"غير ناضجة", 1:"نصف ناضجة", 2:"ناضجة", 3:"تالفة"}
            counts = {v:0 for v in names.values()}
            annotated = arr.copy()
            from PIL import ImageDraw
            canvas = Image.fromarray(annotated)
            draw = ImageDraw.Draw(canvas)
            for box in result.boxes.xyxy.cpu().numpy().astype(int):
                x1,y1,x2,y2 = box.tolist()
                crop = arr[max(0,y1):max(0,y2), max(0,x1):max(0,x2)]
                if crop.size == 0: continue
                pred = classifier.predict(crop, imgsz=160, verbose=False)[0]
                label = str(pred.names[int(pred.probs.top1)]).lower()
                conf = float(pred.probs.top1conf)
                if "raw" in label or "unripe" in label: category="غير ناضجة"
                elif "half" in label or "turn" in label: category="نصف ناضجة"
                elif "rotten" in label: category="تالفة"
                else: category="ناضجة"
                counts[category] += 1
                draw.rectangle((x1,y1,x2,y2), outline="lime", width=4)
                draw.text((x1, max(0,y1-22)), f"{category} {conf:.0%}", fill="white", stroke_width=2, stroke_fill="black")
            st.image(canvas, caption="نتيجة الكشف", use_container_width=True)
            c1,c2,c3,c4 = st.columns(4)
            for col,(label,value) in zip([c1,c2,c3,c4],counts.items()):
                col.metric(label, value)
            st.metric("إجمالي الثمار المكتشفة", sum(counts.values()))
            st.caption("النتائج تقديرية وتعتمد على جودة الصورة وظروف الإضاءة. راجع النتائج ميدانياً قبل اتخاذ قرارات الحصاد.")
        except Exception as e:
            st.error(f"تعذر تشغيل النموذج: {e}")
            st.write("تأكد من اتصال الإنترنت عند أول تشغيل، ثم أعد المحاولة.")
else:
    st.markdown("### طريقة الاستخدام")
    st.write("1. اختر الكاميرا أو ارفع صورة.  2. اضغط ابدأ الكشف والتحليل.  3. ستظهر إطارات حول الثمار مع تصنيف النضج والعدد.")
