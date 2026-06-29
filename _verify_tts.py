from gtts import gTTS
from io import BytesIO

samples = [
    ("en", "Hello world"),
    ("te", "వివరణ సిద్ధం అయింది"),
    ("hi", "परिणाम तैयार है"),
    ("ta", "விளைவு தயாராக உள்ளது"),
    ("kn", "ಫಲಿತಾಂಶ ಸಿದ್ಧವಾಗಿದೆ"),
]

for lang, text in samples:
    buf = BytesIO()
    gTTS(text=text, lang=lang, slow=False).write_to_fp(buf)
    print(lang, "ok", len(buf.getvalue()))
