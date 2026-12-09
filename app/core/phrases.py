"""Fixed spoken phrases (greetings, consent prompts). English and Hindi are complete; other
languages have the greeting and fall back to English for the rest."""
from __future__ import annotations

PHRASES: dict[str, dict[str, str]] = {
    "greet_known": {
        "en": "Hello {name}! Nice to see you again.",
        "hi": "नमस्ते {name}! आपको फिर से देखकर अच्छा लगा।",
        "bn": "নমস্কার {name}! আপনাকে আবার দেখে ভালো লাগছে।",
        "ta": "வணக்கம் {name}! உங்களை மீண்டும் பார்த்ததில் மகிழ்ச்சி.",
        "te": "నమస్కారం {name}! మిమ్మల్ని మళ్లీ చూడటం సంతోషంగా ఉంది.",
        "kn": "ನಮಸ್ಕಾರ {name}! ನಿಮ್ಮನ್ನು ಮತ್ತೆ ನೋಡಿ ಸಂತೋಷವಾಯಿತು.",
        "ml": "നമസ്കാരം {name}! നിങ്ങളെ വീണ്ടും കണ്ടതിൽ സന്തോഷം.",
        "mr": "नमस्कार {name}! तुम्हाला पुन्हा भेटून आनंद झाला.",
        "gu": "નમસ્તે {name}! તમને ફરી મળીને આનંદ થયો.",
        "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ {name}! ਤੁਹਾਨੂੰ ਦੁਬਾਰਾ ਮਿਲ ਕੇ ਖੁਸ਼ੀ ਹੋਈ।",
        "or": "ନମସ୍କାର {name}! ଆପଣଙ୍କୁ ପୁଣି ଦେଖି ଖୁସି ଲାଗିଲା।",
    },
    "greet_many": {
        "en": "Hello {names}! Nice to see you all.",
        "hi": "नमस्ते {names}! आप सबको देखकर अच्छा लगा।",
    },
    "stranger_ask_photo": {
        "en": "Hi, I'm Sonku! I don't think we've met. May I take your photo so I can remember you? Please say yes or no.",
        "hi": "नमस्ते, मैं सोनकू हूँ! मुझे नहीं लगता हम पहले मिले हैं। क्या मैं आपकी फ़ोटो ले सकता हूँ ताकि आपको याद रख सकूँ? कृपया हाँ या ना कहें।",
    },
    "stranger_ask_photo_group": {
        "en": "Hello! I don't think I've met everyone here yet. I'm Sonku. May I take a photo of the new face so I can remember them?",
        "hi": "नमस्ते! लगता है मैं यहाँ सबसे अभी नहीं मिला। मैं सोनकू हूँ। क्या मैं नए व्यक्ति की फ़ोटो ले सकता हूँ ताकि उन्हें याद रख सकूँ?",
    },
    "stranger_photo_taken": {
        "en": "Hi, I'm Sonku! I've just taken a quick photo so I can remember you. What's your name?",
        "hi": "नमस्ते, मैं सोनकू हूँ! मैंने आपको याद रखने के लिए अभी एक फ़ोटो ली है। आपका नाम क्या है?",
    },
    "stranger_ask_name": {
        "en": "Hi, I'm Sonku! I don't think we've met. Who are you?",
        "hi": "नमस्ते, मैं सोनकू हूँ! मुझे नहीं लगता हम मिले हैं। आप कौन हैं?",
    },
    "photo_taken_ask_name": {"en": "Thanks! I've taken your photo. What's your name?", "hi": "धन्यवाद! मैंने आपकी फ़ोटो ले ली है। आपका नाम क्या है?"},
    "photo_consent_retry": {"en": "Sorry, may I take your photo to remember you? Please say yes or no.", "hi": "माफ़ कीजिए, क्या मैं आपकी फ़ोटो ले सकता हूँ? कृपया हाँ या ना कहें।"},
    "name_final_skip": {"en": "No problem, I've thrown the photo away. How can I help?", "hi": "कोई बात नहीं, मैंने फ़ोटो हटा दी है। मैं कैसे मदद करूँ?"},
    "offer_help": {"en": "Is there anything I can help you with?", "hi": "क्या मैं आपकी कोई मदद कर सकता हूँ?"},
    "listening": {"en": "Yes?", "hi": "जी?"},
    "meet_ask_name": {
        "en": "Hi, I'm Sonku! I don't think we've met. What's your name?",
        "hi": "नमस्ते, मैं सोनकू हूँ! मुझे नहीं लगता हम पहले मिले हैं। आपका नाम क्या है?",
    },
    "ask_name": {
        "en": "By the way, I don't think we've met. What's your name?",
        "hi": "वैसे, मुझे नहीं लगता हम पहले मिले हैं। आपका नाम क्या है?",
    },
    "ask_name_again": {"en": "Sorry, I didn't catch your name. Could you say it again?", "hi": "माफ़ कीजिए, मैं आपका नाम नहीं सुन पाया। क्या आप दोबारा बता सकते हैं?"},
    "skip_name": {"en": "No problem, we can skip that. What can I do for you?", "hi": "कोई बात नहीं। मैं आपकी क्या मदद कर सकता हूँ?"},
    "ask_consent": {
        "en": "Nice to meet you, {name}! May I remember your face so I can greet you next time? Please say \"yes, remember me\" or \"no\".",
        "hi": "आपसे मिलकर खुशी हुई, {name}! क्या मैं आपका चेहरा याद रख लूँ ताकि अगली बार आपको पहचान सकूँ? कृपया हाँ या ना कहें।",
    },
    "consent_retry": {"en": "Sorry, was that a yes or a no? I only save your face if you say yes, remember me.", "hi": "माफ़ कीजिए, हाँ या ना? मैं आपका चेहरा तभी सहेजूँगा जब आप हाँ कहेंगे।"},
    "declined": {"en": "Okay, I won't remember your face. How can I help?", "hi": "ठीक है, मैं आपका चेहरा याद नहीं रखूँगा। मैं कैसे मदद करूँ?"},
    "enrolled": {"en": "Thanks, {name}! I'll recognise you next time.", "hi": "धन्यवाद, {name}! अगली बार मैं आपको पहचान लूँगा।"},
    "already_known": {"en": "Oh, I already know you, {name}!", "hi": "अरे, मैं तो आपको पहले से जानता हूँ, {name}!"},
    "enroll_fail": {"en": "I couldn't see your face clearly. Let's try again another time.", "hi": "मैं आपका चेहरा साफ़ नहीं देख पाया। फिर कभी कोशिश करते हैं।"},
    "forgot": {"en": "Done. I've forgotten your face and our conversations.", "hi": "हो गया। मैंने आपका चेहरा और हमारी बातचीत भुला दी है।"},
    "forgot_none": {"en": "I don't have anything stored about you.", "hi": "मेरे पास आपके बारे में कुछ भी सहेजा हुआ नहीं है।"},
    "bye": {"en": "Goodbye! Say my name whenever you need me.", "hi": "अलविदा! ज़रूरत हो तो मेरा नाम पुकारिए।"},
    "llm_down": {"en": "Sorry, I can't reach my brain right now. Please try again in a moment.", "hi": "माफ़ कीजिए, अभी मैं जवाब नहीं दे पा रहा। थोड़ी देर बाद कोशिश कीजिए।"},
    "setup_intro": {
        "en": "Great, let's remember your family! Who is the first person? Please tell me their name.",
        "hi": "बहुत अच्छा, चलिए आपके परिवार को याद करते हैं! पहला व्यक्ति कौन है? कृपया उनका नाम बताइए।",
    },
    "setup_who_next": {"en": "Who's next? What's their name?", "hi": "अगला कौन है? उनका नाम क्या है?"},
    "setup_pose_straight": {"en": "{name}, please look straight at me.", "hi": "{name}, कृपया सीधे मेरी ओर देखिए।"},
    "setup_pose_left": {"en": "Now slowly turn your head to your left.", "hi": "अब धीरे से अपना सिर बाईं ओर घुमाइए।"},
    "setup_pose_right": {"en": "Now slowly turn your head to your right.", "hi": "अब धीरे से अपना सिर दाईं ओर घुमाइए।"},
    "setup_more": {
        "en": "Anyone else to remember? Say yes to add another person, or no if we're done.",
        "hi": "क्या किसी और को याद रखना है? किसी और को जोड़ने के लिए हाँ कहें, या हो गया हो तो ना कहें।",
    },
    "setup_done": {"en": "All done! I'll recognise everyone now.", "hi": "हो गया! अब मैं सबको पहचान लूँगा।"},
    "setup_cancelled": {"en": "Okay, stopping the family setup.", "hi": "ठीक है, परिवार सेटअप रोक रहा हूँ।"},
    "setup_no_camera": {
        "en": "I can't see right now. My camera isn't available, so I can't learn faces.",
        "hi": "मैं अभी देख नहीं पा रहा। मेरा कैमरा उपलब्ध नहीं है, इसलिए चेहरे नहीं सीख सकता।",
    },
    "replace_offer": {
        "en": "Our family list is already full with {n} members, so I can't add someone new. Do you want me to replace one of them with your face? Say yes or no.",
        "hi": "हमारी पारिवारिक सूची पहले से {n} सदस्यों के साथ भरी है, इसलिए मैं किसी नए को नहीं जोड़ सकता। क्या आप चाहते हैं कि मैं उनमें से किसी एक की जगह आपका चेहरा रख दूँ? हाँ या ना कहें।",
    },
    "replace_ask_name": {"en": "Whose saved face should I replace? Tell me their name.", "hi": "किसका सहेजा हुआ चेहरा बदलूँ? उनका नाम बताइए।"},
    "replace_unknown_name": {
        "en": "I could not find that name in our family. Whose face should I replace?",
        "hi": "मुझे हमारे परिवार में वह नाम नहीं मिला। मैं किसका चेहरा बदलूँ?",
    },
    "replace_ask_pin": {"en": "What is our family security word?", "hi": "हमारा पारिवारिक सुरक्षा शब्द क्या है?"},
    "replace_pin_retry": {
        "en": "That doesn't match. One more try: what is our family security word?",
        "hi": "यह मेल नहीं खा रहा। एक बार और: हमारा पारिवारिक सुरक्षा शब्द क्या है?",
    },
    "replace_pin_wrong": {"en": "That's not right, so I won't change anything.", "hi": "यह सही नहीं है, इसलिए मैं कुछ नहीं बदलूँगा।"},
    "replace_no_pin": {
        "en": "No family security word is set yet. Please ask the admin to set one first.",
        "hi": "अभी कोई पारिवारिक सुरक्षा शब्द तय नहीं है। कृपया पहले व्यवस्थापक से तय करने को कहें।",
    },
    "replace_done": {"en": "Done. {name}'s saved face is now updated.", "hi": "हो गया। {name} का सहेजा हुआ चेहरा अब नया है।"},
    "replace_declined": {"en": "Okay, I'll leave everyone as they are.", "hi": "ठीक है, मैं सबको जैसा है वैसा ही रहने दूँगा।"},
    "searching_web": {
        "en": "Let me search the internet for that. One moment.",
        "hi": "मैं इंटरनेट पर इसके बारे में खोज रहा हूँ। एक पल।",
    },
    "startup_notice": {
        "en": ("Hello everyone, I am Sonku. I may take a few seconds to understand your question, "
               "search for the right answer, and remember you and our earlier conversations. "
               "Thank you for your patience."),
        "hi": ("नमस्ते, मैं सोनकू हूँ। आपके सवाल को समझने, सही जवाब खोजने और आपको व हमारी पिछली "
               "बातचीत को याद रखने में मुझे कुछ सेकंड लग सकते हैं। आपके धैर्य के लिए धन्यवाद।"),
    },
    "home_working": {"en": "One moment, I'm looking for your devices.", "hi": "एक पल, मैं आपके उपकरण खोज रहा हूँ।"},
    "home_found": {
        "en": "I found {items}. I've saved them, so now you can say things like turn off the TV.",
        "hi": "मुझे {items} मिले। मैंने इन्हें सहेज लिया है, अब आप कह सकते हैं टीवी बंद करो।",
    },
    "home_none": {
        "en": "I couldn't find any Google TVs or speakers on the Wi-Fi. Make sure they're switched on and on the same network, then try again.",
        "hi": "मुझे वाई-फ़ाई पर कोई गूगल टीवी या स्पीकर नहीं मिला। देखिए कि वे चालू हैं और उसी नेटवर्क पर हैं, फिर दोबारा कोशिश करें।",
    },
    "home_no_cast": {
        "en": "Chromecast control isn't installed. Please ask the admin to install it from the Home tab.",
        "hi": "क्रोमकास्ट नियंत्रण इंस्टॉल नहीं है। कृपया व्यवस्थापक से इसे इंस्टॉल करने को कहें।",
    },
    "home_hue_press": {
        "en": "I found your Hue bridge. Please press the round button on top of it, then say done.",
        "hi": "मुझे आपका ह्यू ब्रिज मिल गया। कृपया उसके ऊपर वाला गोल बटन दबाइए, फिर कहिए हो गया।",
    },
    "home_hue_none": {
        "en": "I couldn't find a Hue bridge. Make sure it's plugged in, or type its address in the admin panel.",
        "hi": "मुझे ह्यू ब्रिज नहीं मिला। देखिए कि वह लगा हुआ है, या व्यवस्थापक पैनल में उसका पता लिखिए।",
    },
    "home_hue_paired": {
        "en": "Done. I connected {n} lights: {items}.",
        "hi": "हो गया। मैंने {n} लाइटें जोड़ लीं: {items}।",
    },
    "home_hue_waiting": {
        "en": "The button still isn't pressed. Press the round button on the bridge, then say done. Or say cancel.",
        "hi": "बटन अभी भी नहीं दबा है। ब्रिज पर गोल बटन दबाइए, फिर कहिए हो गया। या रद्द कहिए।",
    },
    "home_hue_cancelled": {"en": "Okay, I won't connect the lights.", "hi": "ठीक है, मैं लाइटें नहीं जोड़ूँगा।"},
    "home_unknown": {
        "en": "I don't know a device called {name}. Say list my devices to hear them all.",
        "hi": "मैं {name} नाम का कोई उपकरण नहीं जानता। सभी के नाम सुनने के लिए कहिए मेरे उपकरण बताओ।",
    },
    "home_no_devices": {
        "en": "I don't know any smart devices yet. Say connect to Google Home to find them.",
        "hi": "मैं अभी कोई स्मार्ट उपकरण नहीं जानता। उन्हें खोजने के लिए कहिए गूगल होम से जुड़ो।",
    },
    "home_no_media": {
        "en": "There's no TV or speaker to play on. Say connect to Google Home first.",
        "hi": "चलाने के लिए कोई टीवी या स्पीकर नहीं है। पहले कहिए गूगल होम से जुड़ो।",
    },
    "home_no_apps": {
        "en": "I can't open apps by name yet. I can play a link, pause, stop, or change the volume.",
        "hi": "मैं अभी नाम से ऐप नहीं खोल सकता। मैं लिंक चला सकता हूँ, रोक सकता हूँ, या आवाज़ बदल सकता हूँ।",
    },
    "home_announced": {"en": "Announced on {names}.", "hi": "{names} पर घोषणा कर दी।"},
    "home_list": {"en": "Your devices: {items}.", "hi": "आपके उपकरण: {items}।"},
    "home_help": {
        "en": ("You can say turn on the bedroom light, set it to 50 percent, TV volume 30, "
               "pause the TV, play a link on the TV, or announce dinner is ready."),
        "hi": ("आप कह सकते हैं बेडरूम लाइट चालू करो, टीवी आवाज़ 30 करो, टीवी रोको, "
               "या स्पीकर पर घोषणा करो।"),
    },
    "home_disabled": {
        "en": "Smart home control is turned off. The admin can switch it on in Settings.",
        "hi": "स्मार्ट होम नियंत्रण बंद है। व्यवस्थापक इसे सेटिंग्स में चालू कर सकते हैं।",
    },
    "home_matter_help": {
        "en": ("To add a Matter device, open it in the Google Home app, share it to get an 11-digit code, "
               "then read the code to me or type it in the Home tab."),
        "hi": ("मैटर उपकरण जोड़ने के लिए, गूगल होम ऐप में उसे खोलिए, साझा करके 11 अंकों का कोड लीजिए, "
               "फिर वह कोड मुझे सुनाइए या होम टैब में लिखिए।"),
    },
    "home_matter_paired": {
        "en": "Connected {items}. You can control them by name now.",
        "hi": "{items} जुड़ गए। अब आप इन्हें नाम से चला सकते हैं।",
    },
    "home_bridge_help": {
        "en": ("To add me to Google Home, open the app, tap Add, then Matter device, "
               "and scan the QR code in the Home tab. My speaker volume and on-off switch will appear there."),
        "hi": ("मुझे गूगल होम में जोड़ने के लिए, ऐप खोलिए, जोड़ें दबाइए, फिर मैटर उपकरण चुनिए, "
               "और होम टैब में दिया क्यूआर कोड स्कैन कीजिए।"),
    },
    "home_bridge_down": {
        "en": "My Google Home bridge isn't running. Please ask the admin to start it from the setup guide.",
        "hi": "मेरा गूगल होम ब्रिज नहीं चल रहा। कृपया व्यवस्थापक से इसे चालू करने को कहें।",
    },
    "home_bridge_paired": {
        "en": "I'm already in your Google Home app. You can change my volume or switch me off from there.",
        "hi": "मैं पहले से आपके गूगल होम ऐप में हूँ। आप वहाँ से मेरी आवाज़ बदल सकते हैं या मुझे बंद कर सकते हैं।",
    },
    "home_error": {"en": "Sorry, that didn't work: {detail}", "hi": "माफ़ कीजिए, यह नहीं हुआ: {detail}"},
    "routine_list": {"en": "Your routines: {items}.", "hi": "आपकी दिनचर्याएँ: {items}।"},
    "routine_none": {
        "en": "You don't have any routines yet. Create one in the admin panel, then say run and its name.",
        "hi": "आपकी कोई दिनचर्या अभी नहीं है। व्यवस्थापक पैनल में बनाइए, फिर चलाएँ और उसका नाम कहिए।",
    },
    "routine_ran": {"en": "Running {name}: {detail}", "hi": "{name} चला रहा हूँ: {detail}"},
    "routine_error": {"en": "That routine failed: {detail}", "hi": "वह दिनचर्या नहीं चली: {detail}"},
    "routine_off": {
        "en": "Routines are turned off. The admin can switch them on in Settings.",
        "hi": "दिनचर्याएँ बंद हैं। व्यवस्थापक इन्हें सेटिंग्स में चालू कर सकते हैं।",
    },
    "state_answer": {"en": "{answer}, {name} is {st}{extra}.", "hi": "{answer}, {name} {st} है{extra}।"},
    "state_stale": {
        "en": "I can't reach {name} right now. Last I checked {ago}, it was {st}.",
        "hi": "मैं {name} तक अभी नहीं पहुँच पा रहा। {ago} वह {st} था।",
    },
    "state_never": {
        "en": "I don't know yet — I haven't seen {name}.",
        "hi": "मुझे अभी नहीं पता — मैंने {name} को देखा नहीं है।",
    },
    "state_no_record": {
        "en": "I have no record of that, but {name} is currently {st}.",
        "hi": "इसका कोई रिकॉर्ड नहीं है, लेकिन {name} अभी {st} है।",
    },
    "state_list_on": {"en": "On: {items}.", "hi": "चालू हैं: {items}।"},
    "state_list_off": {"en": "Off: {items}.", "hi": "बंद हैं: {items}।"},
    "state_all_off": {"en": "Everything is off.", "hi": "सब कुछ बंद है।"},
    "state_all_on": {"en": "Everything is on.", "hi": "सब कुछ चालू है।"},
    "state_tv_note": {
        "en": "(I didn't check the TVs — ask about one by name.)",
        "hi": "(मैंने टीवी नहीं देखे — किसी एक का नाम लेकर पूछिए।)",
    },
    "state_when": {"en": "{name} turned {st} {ago}{src}.", "hi": "{name} {ago} {st} हुआ{src}।"},
    "safety_alarm": {
        "en": "Warning! I hear a smoke or carbon monoxide alarm going off! Please check immediately!",
        "hi": "चेतावनी! मुझे धुएँ या कार्बन मोनोऑक्साइड का अलार्म बजता सुनाई दे रहा है! कृपया तुरंत देखिए!",
    },
    "safety_glass": {
        "en": "I heard something that might be breaking glass. Everything may be fine, but please check.",
        "hi": "मुझे कुछ ऐसा सुनाई दिया जो टूटता शीशा हो सकता है। सब ठीक हो सकता है, लेकिन कृपया देख लीजिए।",
    },
    "safety_quiet": {
        "en": "All quiet. No danger sounds in the last 24 hours.",
        "hi": "सब शांत है। पिछले 24 घंटों में कोई खतरनाक आवाज़ नहीं।",
    },
    "safety_report": {
        "en": "{n} safety alerts in the last day: {items}.",
        "hi": "पिछले दिन में {n} सुरक्षा चेतावनियाँ: {items}।",
    },
    "safety_off": {
        "en": "Safety listening is turned off. The admin can switch it on in Settings.",
        "hi": "सुरक्षा सुनवाई बंद है। व्यवस्थापक इसे सेटिंग्स में चालू कर सकते हैं।",
    },
}

SETUP_POSES = ("setup_pose_straight", "setup_pose_left", "setup_pose_right")


def phrase(key: str, lang: str = "en", **fmt) -> str:
    table = PHRASES[key]
    return table.get(lang, table["en"]).format(**fmt)


def phrase_lang(key: str, lang: str) -> str:
    """Language the phrase is actually written in (English when that language has no translation)."""
    return lang if lang in PHRASES[key] else "en"


def setup_pose_prompts(name: str, lang: str) -> list[str]:
    """Spoken prompts for guided enrolment: straight, left, right (extra format args are ignored)."""
    return [phrase(key, phrase_lang(key, lang), name=name) for key in SETUP_POSES]


_AND = {"en": "and", "hi": "और", "bn": "এবং", "ta": "மற்றும்", "te": "మరియు", "kn": "ಮತ್ತು", "mr": "आणि",
        "gu": "અને", "pa": "ਅਤੇ", "or": "ଏବଂ", "ml": "ഒപ്പം"}


def join_names(names: list[str], lang: str = "en") -> str:
    """'Asha', 'Ravi' and 'Meera' -> 'Asha, Ravi and Meera' (with the word for "and" in that language)."""
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + f" {_AND.get(lang, 'and')} " + names[-1]
