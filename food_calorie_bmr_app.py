import streamlit as st
import os
import io
import base64
from PIL import Image
import numpy as np
import csv
import json

# Optional imports
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import img_to_array
    TENSORFLOW_AVAILABLE = True
except Exception as e:
    TENSORFLOW_AVAILABLE = False

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CALORIES_CSV = os.path.join(APP_DIR, 'calories_store.csv')
MODEL_PATH = os.path.join(APP_DIR, 'model.h5')

# --- METs data ---
METS = {
    "Canoeing, leisurely": 2.5,
    "Croquet": 2.5,
    "Dancing, ballroom, slow": 2.9,
    "Fishing, standing": 2.5,
    "Golf with a cart": 2.5,
    "Housework, light": 2.5,
    "Playing catch": 2.5,
    "Playing a piano": 2.5,
    "Sitting quietly": 1.0,
    "Stretching exercises, yoga": 2.5,
    "Walking, 2 mph": 2.5,
    "Running, 8 min/mile": 12.5,
    "Swimming, moderate pace": 4.5,
    "Tennis": 7.0,
    "Cycling, 12-13 mph": 8.0
}

# --- Calories CSV helpers ---
def ensure_calories_store():
    if not os.path.exists(CALORIES_CSV):
        default = {
            'apple': 95,
            'banana': 105,
            'orange': 62,
            'egg (large)': 78,
            'rice (1 cup cooked)': 206,
            'bread (1 slice)': 79,
            'chicken breast (100g)': 165,
            'burger': 354,
            'pizza (slice)': 285,
            'salad (basic, no dressing)': 150
        }
        with open(CALORIES_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['food', 'calories'])
            for k, v in default.items():
                writer.writerow([k, v])

def load_calories():
    ensure_calories_store()
    data = {}
    with open(CALORIES_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data[row['food']] = float(row['calories'])
    return data

def save_food_calorie(food, calories):
    data = load_calories()
    data[food] = float(calories)
    with open(CALORIES_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['food', 'calories'])
        for k, v in sorted(data.items()):
            writer.writerow([k, v])

# --- Model setup ---
MODEL, CLASS_NAMES = None, None
if TENSORFLOW_AVAILABLE and os.path.exists(MODEL_PATH):
    try:
        MODEL = load_model(MODEL_PATH)
        cn_path = os.path.join(APP_DIR, 'class_names.json')
        if os.path.exists(cn_path):
            with open(cn_path, 'r') as f:
                CLASS_NAMES = json.load(f)
    except Exception as e:
        MODEL = None

def preprocess_image(image, size=(224, 224)):
    image = image.convert('RGB').resize(size)
    arr = img_to_array(image) / 255.0
    return np.expand_dims(arr, 0)

def dummy_predict(image):
    arr = np.array(image.convert('RGB'))
    avg = np.mean(arr.reshape(-1, 3), axis=0)
    if avg[1] > avg[0] and avg[1] > avg[2]:
        return 'salad'
    return 'food item'

def predict_food(image):
    if MODEL is not None:
        try:
            preds = MODEL.predict(preprocess_image(image))
            idx = int(np.argmax(preds))
            return CLASS_NAMES[idx] if CLASS_NAMES else str(idx)
        except:
            return dummy_predict(image)
    return dummy_predict(image)

# --- Streamlit UI ---
st.title('🍎 Food Calorie + BMR + METs Calculator')

# Food image upload
st.header('1️⃣ Upload Food Image')
uploaded = st.file_uploader('Upload a food image', type=['jpg', 'jpeg', 'png'])
cal_data = load_calories()
food_pred, food_cals = None, None
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption='Uploaded image', width=300)
    food_pred = predict_food(img)
    st.success(f'Prediction: {food_pred}')
    food_cals = cal_data.get(food_pred.lower(), 'Not found')
    st.info(f'Calories per serving: {food_cals}')

# BMR and Exercise
st.header('2️⃣ Calculate BMR and Exercise Burn')
with st.form('bmr_form'):
    sex = st.selectbox('Sex', ['male', 'female'])
    age = st.number_input('Age (years)', 1, 120, 25)
    weight = st.number_input('Weight (kg)', 1.0, 300.0, 70.0)
    height = st.number_input('Height (cm)', 50.0, 250.0, 170.0)
    intake = st.number_input('Calorie Intake (kcal)', 0.0, 10000.0, float(food_cals) if isinstance(food_cals, (int, float)) else 2000.0)
    exercise = st.selectbox('Exercise', list(METS.keys()))
    duration = st.number_input('Duration (minutes)', 1.0, 600.0, 30.0)
    submitted = st.form_submit_button('Compute')

if 'submitted' in locals() and submitted:
    bmr = (10 * weight + 6.25 * height - 5 * age + (5 if sex == 'male' else -161))
    mets_val = METS.get(exercise, 1.0)
    cal_per_min = mets_val * 3.5 * weight / 200.0
    burn = cal_per_min * duration
    net = intake - (bmr + burn)

    st.subheader('Results')
    st.write(f'**BMR:** {bmr:.2f} kcal/day')
    st.write(f'**Calories burned from exercise:** {burn:.2f} kcal')
    st.write(f'**Net Calories:** {net:.2f} kcal')
    if net > 0:
        st.success('Caloric Surplus → Potential weight gain')
    else:
        st.warning('Caloric Deficit → Potential weight loss')

# Admin
st.header('3️⃣ Manage Food Calorie Mapping')
with st.form('add_food'):
    food_name = st.text_input('Food name')
    food_cal = st.number_input('Calories (kcal)', 0.0, 5000.0, 100.0)
    add = st.form_submit_button('Add / Update Food')
    if add and food_name:
        save_food_calorie(food_name.lower(), food_cal)
        st.success(f'Saved {food_name} : {food_cal} kcal')

st.write('### Existing Food-Calorie Data')
for k, v in sorted(cal_data.items()):
    st.write(f'{k}: {v} kcal')