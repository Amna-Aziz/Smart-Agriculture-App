"""Rule-based Agri Assistant chat responses."""

import re

from data import (
    URDU_ASSISTANT_RESPONSES,
    URDU_DISEASE_NAMES,
    URDU_TREATMENT_DB,
    treatment_db,
)


def get_agri_assistant_response(question: str, ui_language: str = "English") -> str:
    query = re.sub(r"[^\w]+", " ", question.lower(), flags=re.UNICODE).strip()
    disease_aliases = {
        "apple scab": ["Apple___Apple_scab"],
        "سیب کا اسکیب": ["Apple___Apple_scab"],
        "black rot": ["Apple___Black_rot", "Grape___Black_rot"],
        "سیاہ سڑن": ["Apple___Black_rot", "Grape___Black_rot"],
        "cedar apple rust": ["Apple___Cedar_apple_rust"],
        "دیودار سیب کا زنگ": ["Apple___Cedar_apple_rust"],
        "gray leaf spot": ["Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"],
        "grey leaf spot": ["Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"],
        "سرمئی دھبوں کی بیماری": ["Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"],
        "common rust": ["Corn_(maize)___Common_rust_"],
        "عام زنگ": ["Corn_(maize)___Common_rust_"],
        "northern leaf blight": ["Corn_(maize)___Northern_Leaf_Blight"],
        "شمالی پتوں کا جھلساؤ": ["Corn_(maize)___Northern_Leaf_Blight"],
        "esca": ["Grape___Esca_(Black_Measles)"],
        "black measles": ["Grape___Esca_(Black_Measles)"],
        "اسکا": ["Grape___Esca_(Black_Measles)"],
        "grape leaf blight": ["Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"],
        "انگور کے پتوں کا جھلساؤ": ["Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"],
        "early blight": ["Potato___Early_blight"],
        "ابتدائی جھلساؤ": ["Potato___Early_blight"],
        "late blight": ["Potato___Late_blight", "Tomato___Late_blight"],
        "پچھیتی جھلساؤ": ["Potato___Late_blight", "Tomato___Late_blight"],
        "bacterial spot": ["Tomato___Bacterial_spot"],
        "بیکٹیریائی دھبے": ["Tomato___Bacterial_spot"],
        "septoria": ["Tomato___Septoria_leaf_spot"],
        "سیپٹوریا": ["Tomato___Septoria_leaf_spot"],
        "target spot": ["Tomato___Target_Spot"],
        "ٹارگٹ دھبے": ["Tomato___Target_Spot"],
        "mosaic virus": ["Tomato___Tomato_mosaic_virus"],
        "موزیک وائرس": ["Tomato___Tomato_mosaic_virus"],
    }

    matched_classes = {
        class_name
        for phrase, class_names in disease_aliases.items()
        if phrase in query
        for class_name in class_names
    }
    crop_aliases = {
        "apple": ("apple", "سیب"),
        "corn": ("corn", "maize", "مکئی"),
        "grape": ("grape", "انگور"),
        "potato": ("potato", "آلو"),
        "tomato": ("tomato", "ٹماٹر"),
    }
    crops_in_question = {
        crop for crop, aliases in crop_aliases.items()
        if any(alias in query for alias in aliases)
    }
    if crops_in_question:
        matched_classes = {
            class_name for class_name in matched_classes
            if any(crop in class_name.lower() for crop in crops_in_question)
        }

    if matched_classes:
        if len(matched_classes) > 1:
            if ui_language == "اردو":
                return URDU_ASSISTANT_RESPONSES["black_rot_clarify"]
            return "Black rot affects both apple and grape in this app. Which crop are you asking about?"
        class_name = next(iter(matched_classes))
        crop_name, disease_name = class_name.split("___", maxsplit=1)
        treatment = treatment_db.get(class_name)
        if ui_language == "اردو":
            urdu_treatment = URDU_TREATMENT_DB.get(class_name, URDU_ASSISTANT_RESPONSES["disease"])
            disease_label = URDU_DISEASE_NAMES.get(class_name, disease_name.replace("_", " "))
            return f"**{disease_label}**: {urdu_treatment} {URDU_ASSISTANT_RESPONSES['label_safety']}"
        return (
            f"For **{crop_name.replace('_', ' ')} {disease_name.replace('_', ' ')}**: {treatment} "
            "Follow the product label and local agricultural guidance for approved products and application rates."
        )

    if any(term in query for term in ("spray", "fungicide", "pesticide", "chemical", "when to spray", "kab spray", "chhirkao", "اسپرے", "چھڑکاؤ", "فنگس کش", "کیڑے مار")):
        if ui_language == "اردو":
            return URDU_ASSISTANT_RESPONSES["spray"]
        return (
            "Spray choice and timing depend on the crop and confirmed disease. Check the product label, wear the listed "
            "protective equipment, and avoid spraying in wind or when rain is expected soon. Tell me the crop and symptoms "
            "for more targeted guidance."
        )

    if any(term in query for term in ("soil", "nutrient", "fertilizer", "fertiliser", "urea", "dap", "potash", "ph", "npk", "mitti", "khad", "khaad", "zameen", "مٹی", "کھاد", "یوریا", "فاسفورس", "پوٹاش", "نائٹروجن", "غذائیت")):
        if ui_language == "اردو":
            return URDU_ASSISTANT_RESPONSES["soil"]
        return (
            "Use the Soil Advisory for lab values and the NPK Fertilizer Requirement Calculator for crop-specific target "
            "rates. Enter N, P₂O₅, and K₂O targets in kg/acre; the calculator accounts for nitrogen supplied by DAP. "
            "Soil-test mg/kg values alone do not determine a fertilizer dose without crop and soil context."
        )

    if any(term in query for term in ("rain", "weather", "humidity", "spraying conditions", "barish", "mausam", "baarish", "موسم", "بارش", "نمی")):
        if ui_language == "اردو":
            return URDU_ASSISTANT_RESPONSES["weather"]
        return (
            "Rain can wash off a spray, and high humidity can favor some leaf diseases. Check the Weather Engine before "
            "spraying, follow the product label's rain-free interval, and avoid treating crops in strong wind."
        )

    if any(term in query for term in ("disease", "symptom", "leaf", "spot", "yellow", "diagnos", "bimari", "beemari", "alamat", "patta", "patte", "بیماری", "علامات", "پتے", "دھبے", "پیلا")):
        if ui_language == "اردو":
            return URDU_ASSISTANT_RESPONSES["disease"]
        return (
            "Upload a clear leaf image in the diagnosis panel for a model prediction. It is a screening aid, not a "
            "confirmed diagnosis; crop, symptom spread, and growing conditions help distinguish similar diseases."
        )

    if ui_language == "اردو":
        return URDU_ASSISTANT_RESPONSES["fallback"]
    return (
        "I can help with common crop diseases, spray safety, soil nutrients, and weather. Share the crop, visible "
        "symptoms, growth stage, and your question so I can point you to the most relevant guidance."
    )
