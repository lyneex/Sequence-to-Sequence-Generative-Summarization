"""Create the small, synthetic demo corpora shipped with the project.

These examples are original text written for UI demos and smoke tests.  They are
*not* a substitute for the IndicNLG benchmark; run ``scripts/download_data.py``
to fetch the real MultiIndicSentenceSummarizationSS splits.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"

HINDI = [
    (
        "भारतीय अंतरिक्ष अनुसंधान संगठन (इसरो) ने शुक्रवार को कहा कि चंद्रयान-3 मिशन की सभी प्रणालियाँ सामान्य रूप से काम कर रही हैं और अगले सप्ताह नियोजित लैंडिंग के लिए तैयारी पूरी कर ली गई है।",
        "चंद्रयान-3 की लैंडिंग की तैयारी पूरी",
    ),
    (
        "दिल्ली में बुधवार सुबह हुई तेज़ बारिश के कारण कई इलाकों में जलभराव हो गया, जिससे यातायात बुरी तरह प्रभावित हुआ और स्कूलों को एक घंटा देर से खोलने का आदेश दिया गया।",
        "तेज़ बारिश से दिल्ली में जलभराव, यातायात प्रभावित",
    ),
    (
        "केंद्रीय स्वास्थ्य मंत्रालय ने बृहस्पतिवार को बताया कि देश में कोविड-19 के 1,200 नए मामले सामने आए हैं तथा 15 लोगों की मौत हुई है।",
        "देश में कोविड के 1,200 नए मामले, 15 की मौत",
    ),
    (
        "मुंबई की एक अदालत ने बुधवार को 2013 के एक धोखाधड़ी मामले में दो पूर्व अधिकारियों को पाँच साल की सज़ा सुनाई और 10 लाख रुपये का जुर्माना लगाया।",
        "धोखाधड़ी मामले में दो पूर्व अधिकारियों को पाँच साल की सज़ा",
    ),
    (
        "भारतीय क्रिकेट टीम ने रविवार को खेले गए तीसरे एकदिवसीय मैच में ऑस्ट्रेलिया को छह विकेट से हराकर सीरीज़ 2-1 से जीत ली।",
        "भारत ने ऑस्ट्रेलिया को हराकर सीरीज़ जीती",
    ),
    (
        "शिक्षा मंत्रालय ने घोषणा की है कि अगले शैक्षणिक सत्र से सभी सरकारी स्कूलों में कक्षा छह से आठ तक कंप्यूटर शिक्षा अनिवार्य की जाएगी।",
        "सरकारी स्कूलों में कंप्यूटर शिक्षा अनिवार्य",
    ),
]

BENGALI = [
    (
        "ভারতীয় মহাকাশ গবেষণা সংস্থা শুক্রবার জানিয়েছে যে চন্দ্রযান-৩ মিশনের সমস্ত ব্যবস্থা স্বাভাবিকভাবে কাজ করছে এবং আগামী সপ্তাহে পরিকল্পিত অবতরণের প্রস্তুতি সম্পূর্ণ হয়েছে।",
        "চন্দ্রযান-৩ অবতরণের প্রস্তুতি সম্পূর্ণ",
    ),
    (
        "ঢাকায় বুধবার সকালে ভারী বৃষ্টির কারণে অনেক এলাকায় জল জমে যায়, যার ফলে যান চলাচল ব্যাহত হয় এবং স্কুল এক ঘণ্টা দেরিতে খোলার নির্দেশ দেওয়া হয়।",
        "ভারী বৃষ্টিতে ঢাকায় জল জমা, যান চলাচল ব্যাহত",
    ),
    (
        "স্বাস্থ্য মন্ত্রণালয় বৃহস্পতিবার জানিয়েছে যে দেশে করোনাভাইরাসের ১,২০০ নতুন সংক্রমণ শনাক্ত হয়েছে এবং ১৫ জনের মৃত্যু হয়েছে।",
        "দেশে করোনার ১,২০০ নতুন সংক্রমণ, ১৫ মৃত্যু",
    ),
    (
        "ভারতীয় ক্রিকেট দল রবিবার তৃতীয় একদিনের ম্যাচে অস্ট্রেলিয়াকে ছয় উইকেটে হারিয়ে সিরিজ ২-১ ব্যবধানে জিতে নিয়েছে।",
        "ভারতের সিরিজ জয়",
    ),
]

TAMIL = [
    (
        "இந்திய விண்வெளி ஆய்வு நிறுவனம் வெள்ளிக்கிழமை சந்திரயான்-3 திட்டத்தின் அனைத்து அமைப்புகளும் இயல்பாக செயல்படுவதாகவும், அடுத்த வாரம் திட்டமிடப்பட்ட தரையிறக்கத்திற்கான ஏற்பாடுகள் முழுமையடைந்துள்ளதாகவும் தெரிவித்தது.",
        "சந்திரயான்-3 தரையிறக்கத்திற்கான ஏற்பாடுகள் முழுமை",
    ),
    (
        "சென்னையில் புதன்கிழமை காலை பலத்த மழை பெய்ததால் பல பகுதிகளில் வெள்ளம் ஏற்பட்டது, இதனால் போக்குவரத்து பாதிக்கப்பட்டது.",
        "கனமழையால் சென்னையில் வெள்ளம், போக்குவரத்து பாதிப்பு",
    ),
    (
        "மத்திய சுகாதார அமைச்சகம் வியாழக்கிழமை நாட்டில் கொரோனா வைரஸின் 1,200 புதிய தொற்றுகள் பதிவாகியுள்ளதாகவும், 15 பேர் உயிரிழந்ததாகவும் தெரிவித்தது.",
        "நாட்டில் கொரோனா 1,200 புதிய தொற்று, 15 உயிரிழப்பு",
    ),
    (
        "இந்திய கிரிக்கெட் அணி ஞாயிற்றுக்கிழமை நடந்த மூன்றாவது ஒருநாள் போட்டியில் ஆஸ்திரேலியாவை ஆறு விக்கெட் வித்தியாசத்தில் வென்று தொடரை 2-1 என வென்றது.",
        "ஆஸ்திரேலியாவை வீழ்த்தி இந்தியா தொடர் வெற்றி",
    ),
]

MARATHI = [
    (
        "भारतीय अवकाश संशोधन संस्थेने शुक्रवारी सांगितले की चांद्रयान-3 मोहिमेच्या सर्व प्रणाली सामान्यपणे कार्यरत आहेत आणि पुढील आठवड्यातील नियोजित उतरणीची तयारी पूर्ण झाली आहे.",
        "चांद्रयान-3 उतरणीची तयारी पूर्ण",
    ),
    (
        "मुंबईत बुधवारी सकाळी झालेल्या जोरदार पावसामुळे अनेक भागात पाणी साचले, त्यामुळे वाहतूक विस्कळीत झाली आणि शाळा एक तास उशिरा सुरू करण्याचे आदेश देण्यात आले.",
        "जोरदार पावसामुळे मुंबईत पाणी साचले, वाहतूक विस्कळीत",
    ),
    (
        "केंद्रीय आरोग्य मंत्रालयाने गुरुवारी सांगितले की देशात कोविड-19 चे 1,200 नवीन रुग्ण आढळले असून 15 जणांचा मृत्यू झाला आहे.",
        "देशात कोविडचे 1,200 नवीन रुग्ण, 15 मृत्यू",
    ),
    (
        "भारतीय क्रिकेट संघाने रविवारी झालेल्या तिसऱ्या एकदिवसीय सामन्यात ऑस्ट्रेलियाला सहा गडी राखून पराभूत करत मालिका 2-1 ने जिंकली.",
        "ऑस्ट्रेलियाला हरवत भारताने मालिका जिंकली",
    ),
]

TELUGU = [
    (
        "భారత అంతరిక్ష పరిశోధన సంస్థ శుక్రవారం చంద్రయాన్-3 మిషన్ యొక్క అన్ని వ్యవస్థలు సాధారణంగా పనిచేస్తున్నాయని, వచ్చే వారం ప్రణాళిక చేసిన ల్యాండింగ్ కోసం సన్నాహాలు పూర్తయ్యాయని తెలిపింది.",
        "చంద్రయాన్-3 ల్యాండింగ్ సన్నాహాలు పూర్తి",
    ),
    (
        "హైదరాబాద్‌లో బుధవారం ఉదయం కురిసిన భారీ వర్షం వల్ల పలు ప్రాంతాల్లో నీరు నిలిచింది, దీనివల్ల రాకపోకలు ప్రభావితమయ్యాయి.",
        "భారీ వర్షంతో హైదరాబాద్‌లో నీరు నిలిచి రాకపోకలు ప్రభావితం",
    ),
    (
        "కేంద్ర ఆరోగ్య మంత్రిత్వ శాఖ గురువారం దేశంలో కోవిడ్-19 కేసులు 1,200 కొత్తగా నమోదయ్యాయని, 15 మంది మృతి చెందారని తెలిపింది.",
        "దేశంలో కోవిడ్ 1,200 కొత్త కేసులు, 15 మరణాలు",
    ),
    (
        "భారత క్రికెట్ జట్టు ఆదివారం జరిగిన మూడో వన్డేలో ఆస్ట్రేలియాను ఆరు వికెట్ల తేడాతో ఓడించి సిరీస్‌ను 2-1తో గెలుచుకుంది.",
        "ఆస్ట్రేలియాను ఓడించి భారత్ సిరీస్ విజయం",
    ),
]

ENGLISH_DOCUMENTS = [
    (
        "The Indian Space Research Organisation (ISRO) said on Friday that its Chandrayaan-3 "
        "mission remains on schedule after a series of orbital manoeuvres. All spacecraft "
        "systems are healthy and the lander is expected to touch down near the lunar south "
        "pole next week.\n\n"
        "Engineers at the mission control centre in Bengaluru have completed the final "
        "software checks. The lander will attempt a fully autonomous descent, using onboard "
        "cameras and laser altimeters to avoid boulders. If successful, India will become the "
        "fourth country to soft-land on the Moon.\n\n"
        "The mission carries a six-wheeled rover designed to study the lunar soil for about "
        "two weeks. Scientists hope the data will improve understanding of water ice near the "
        "south pole, a resource that could support future human missions.",
        "India's Chandrayaan-3 mission is on schedule for a lunar south pole landing next week, "
        "ISRO said, with all spacecraft systems healthy. A successful touchdown would make India "
        "the fourth country to soft-land on the Moon. The rover will study the lunar soil for "
        "about two weeks.",
    ),
    (
        "Coastal cities in Asia are accelerating plans to protect themselves from rising seas "
        "and stronger storms. In Jakarta, authorities are completing a sea wall and pumping "
        "network after repeated flooding displaced thousands of residents.\n\n"
        "Urban planners say the most effective strategies combine hard infrastructure with "
        "nature-based solutions such as mangrove restoration. Mangroves absorb wave energy and "
        "provide nursery habitat for fish, but they need space that is often claimed by "
        "property developers.\n\n"
        "Researchers warn that adaptation funding remains far below what is needed. A recent "
        "assessment estimated that protecting vulnerable coastlines would require tens of "
        "billions of dollars each year, with the poorest communities facing the largest gap.",
        "Asian coastal cities are building sea walls and restoring mangroves to adapt to rising "
        "seas and stronger storms. Experts say hybrid infrastructure is most effective, but "
        "adaptation funding remains far below the estimated need, with poor communities most "
        "exposed.",
    ),
    (
        "A team of researchers has developed a low-cost sensor that can detect arsenic in "
        "drinking water within minutes. The device uses a paper strip coated with nanoparticles "
        "and a smartphone camera to measure colour changes.\n\n"
        "Arsenic contamination affects millions of people in South Asia, where groundwater is "
        "widely used for drinking and irrigation. Long-term exposure can cause skin lesions, "
        "cardiovascular disease and cancer. Existing laboratory tests are accurate but slow and "
        "expensive for rural households.\n\n"
        "In field trials across 120 villages, the sensor matched laboratory results in more "
        "than 90 percent of samples. The researchers plan to manufacture the strips locally and "
        "release the detection app as open source, so that health workers can map contaminated "
        "wells and prioritise safe water supplies.",
        "Researchers have created a low-cost paper-strip sensor that detects arsenic in drinking "
        "water within minutes using a smartphone camera. In trials across 120 villages it matched "
        "laboratory results in over 90 percent of samples. The team plans local manufacturing and "
        "an open-source app to help health workers map contaminated wells.",
    ),
]


def write_csv(path: Path, rows: list[tuple[str, str]], input_column: str, target_column: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", input_column, target_column])
        for index, (source, target) in enumerate(rows, start=1):
            writer.writerow([f"{path.stem}-{index:03d}", source, target])


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    for code, rows in {
        "hi": HINDI,
        "bn": BENGALI,
        "ta": TAMIL,
        "mr": MARATHI,
        "te": TELUGU,
    }.items():
        write_csv(SAMPLES / f"{code}_sample.csv", rows, "input", "target")
    write_csv(SAMPLES / "en_sample.csv", ENGLISH_DOCUMENTS, "article", "highlights")
    manifest = {
        "description": "Synthetic demo data for UI development and tests (not the IndicNLG benchmark).",
        "languages": ["hi", "bn", "ta", "mr", "te", "en"],
        "files": sorted(path.name for path in SAMPLES.glob("*_sample.csv")),
    }
    (SAMPLES / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(manifest['files'])} sample files to {SAMPLES}")


if __name__ == "__main__":
    main()
