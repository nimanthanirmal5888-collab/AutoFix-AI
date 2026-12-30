from flask import Flask, render_template, request, redirect, url_for, session
from pdf_report import generate_pdf_report
from database import create_database, save_diagnosis, get_user_profile, save_user_profile
import markdown
import pandas as pd
import joblib
import re
import uuid
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from ai_agent import diagnose_vehicle

from interactive_diagnosis import (
    generate_followup_questions,
    analyze_followup_answers
)
from cost_estimator import estimate_repair_cost
from agent_coordinator import AutoFixCoordinator
from transmission_validator import validate_transmission_symptom

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Initialize Flask
app = Flask(__name__)
with open("/home/NimanthaNirmal/.autofix_secret_key", "r") as key_file:
    app.secret_key = key_file.read().strip()

app.config["PERMANENT_SESSION_LIFETIME"] = 60 * 60 * 24 * 365
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SECURE"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024  # 3 MB profile-photo limit
create_database()
@app.before_request
def ensure_device_id():
    if "device_id" not in session:
        session["device_id"] = str(uuid.uuid4())

    session.permanent = True

# Load calibrated Linear SVM model
model = joblib.load("model/vehicle_model_3000_candidate.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("model/tfidf_vectorizer_3000_candidate.pkl")

# Load dataset
df = pd.read_csv("dataset/vehicle_problems.csv")
# Initialize Multi-Agent Coordinator
coordinator = AutoFixCoordinator(
    model=model,
    vectorizer=vectorizer,
    problem_dataset=df
)


# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# Optional local user profile (no login or registration)
@app.route("/profile", methods=["GET", "POST"])
def profile():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        if email and ("@" not in email or "." not in email.rsplit("@", 1)[-1]):
            return render_template("profile.html", profile=get_user_profile(), error="Please enter a valid email address."), 400

        current_profile = get_user_profile()
        photo_path = current_profile.get("photo_path", "")
        photo = request.files.get("profile_photo")
        if photo and photo.filename:
            try:
                photo.stream.seek(0)
                with Image.open(photo.stream) as image:
                    image.verify()
                    image_format = (image.format or "").upper()
                if image_format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Please upload a JPG, PNG or WEBP image.")
                extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[image_format]
                upload_dir = Path(app.static_folder) / "uploads" / "profile"
                upload_dir.mkdir(parents=True, exist_ok=True)
                filename = f"{uuid.uuid4().hex}{extension}"
                photo.stream.seek(0)
                with Image.open(photo.stream) as image:
                    image = image.convert("RGB")
                    image.thumbnail((900, 900))
                    image.save(upload_dir / filename, format="JPEG", quality=88, optimize=True)
                photo_path = f"uploads/profile/{filename}"
            except (UnidentifiedImageError, OSError, ValueError):
                return render_template("profile.html", profile=current_profile, error="Upload a valid JPG, PNG or WEBP image (maximum 3 MB)."), 400

        save_user_profile({
            "full_name": request.form.get("full_name", ""),
            "email": email,
            "phone": request.form.get("phone", ""),
            "address": request.form.get("address", ""),
            "photo_path": photo_path,
        })
        return render_template("profile.html", profile=get_user_profile(), success="Profile saved successfully.")
    return render_template("profile.html", profile=get_user_profile())

# Diagnosis page
@app.route("/diagnosis")
def diagnosis():
    return render_template("diagnosis.html")


@app.route("/history")
def history():
    import sqlite3

    search_query = request.args.get("search", "").strip()
    device_id = session["device_id"]

    conn = sqlite3.connect("autofix_history.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    if search_query:
        cursor.execute("""
            SELECT * FROM diagnosis_history
            WHERE device_id = ?
            AND (
                vehicle_make LIKE ?
                OR vehicle_model LIKE ?
                OR predicted_problem LIKE ?
                OR symptoms LIKE ?
            )
            ORDER BY created_at DESC
        """, (
            device_id,
            f"%{search_query}%",
            f"%{search_query}%",
            f"%{search_query}%",
            f"%{search_query}%"
        ))
    else:
        cursor.execute("""
            SELECT * FROM diagnosis_history
            WHERE device_id = ?
            ORDER BY created_at DESC
        """, (device_id,))

    history_records = cursor.fetchall()
    conn.close()

    return render_template(
        "history.html",
        history_records=history_records,
        search_query=search_query
    )


# AI prediction
@app.route("/predict", methods=["POST"])
def predict():

    symptom = request.form.get("symptom", "").strip()
    make = request.form.get("make", "").strip()
    vehicle_model = request.form.get("vehicle_model", "").strip()
    year = request.form.get("year", "").strip()
    transmission_type = request.form.get("transmission_type", "").strip()

    if transmission_type not in {"Manual", "Automatic"}:
        return "Please select Manual or Automatic transmission.", 400

    # Validate symptom length and basic vehicle relevance.
    if len(symptom) < 5 or len(symptom) > 500:
        return "Please enter a symptom between 5 and 500 characters.", 400

    if len(clean_text(symptom).split()) < 3:
        return "Please describe your vehicle problem in more detail.", 400

    vehicle_keywords = [
        "engine", "car", "vehicle", "battery", "brake",
        "fuel", "coolant", "radiator", "overheat",
        "starting", "start", "stopping", "stop",
        "smoke", "leak", "noise", "vibration",
        "petrol", "diesel", "temperature", "oil",
        "headlight", "lights", "accelerator", "stall",
        "crank", "gear", "fluid", "pedal"
    ]

    cleaned_words = clean_text(symptom).split()

    if not any(word in vehicle_keywords for word in cleaned_words):
        return "Please describe a vehicle-related problem.", 400

    # NEW: transmission-aware symptom validation, before the ML model runs.
    validation = validate_transmission_symptom(
        symptom=symptom,
        transmission_type=transmission_type,
    )
    if not validation.allowed:
        app.logger.warning(
            "Transmission mismatch: selected=%s detected=%s terms=%s",
            validation.selected_transmission,
            validation.detected_transmission,
            validation.matched_terms,
        )
        return render_template(
            "transmission_warning.html",
            validation=validation,
            make=make,
            vehicle_model=vehicle_model,
            year=year,
            transmission_type=transmission_type,
            symptom=symptom,
            form_action="/predict",
        ), 400

    # Coordinator manages the diagnosis and follow-up agents.
    try:
        result = coordinator.start_diagnosis(
            symptom=symptom,
            make=make,
            vehicle_model=vehicle_model,
            year=year,
            transmission_type=transmission_type
        )

    except Exception:
        app.logger.exception("Multi-Agent Diagnosis Error")
        return "Unable to generate diagnosis questions. Please try again.", 503

    return render_template(
        "interactive_diagnosis.html",
        symptom=symptom,
        prediction=result["prediction"],
        make=make,
        vehicle_model=vehicle_model,
        year=year,
        transmission_type=transmission_type,
        questions=result["questions"],
        confidence_message=result["confidence_message"]
    )


# Interactive diagnosis answer submission
@app.route("/submit-interactive-answers", methods=["POST"])
def submit_interactive_answers():

    symptom = request.form.get("symptom", "").strip()
    submitted_prediction = request.form.get("prediction", "").strip()
    make = request.form.get("make", "").strip()
    vehicle_model = request.form.get("vehicle_model", "").strip()
    year = request.form.get("year", "").strip()
    transmission_type = request.form.get("transmission_type", "").strip()

    questions = [
        request.form.get("question_1", "").strip(),
        request.form.get("question_2", "").strip(),
        request.form.get("question_3", "").strip()
    ]

    answers = [
        request.form.get("answer_1", "").strip(),
        request.form.get("answer_2", "").strip(),
        request.form.get("answer_3", "").strip()
    ]

    if not all([symptom, submitted_prediction, make, vehicle_model, year]):
        return "Missing vehicle or diagnosis information.", 400

    if transmission_type not in {"Manual", "Automatic"}:
        return "Please select Manual or Automatic transmission.", 400

    if not all(questions) or not all(answers):
        return "Please answer all three questions.", 400

    # Re-check on the server in case a request is submitted without using
    # the initial diagnosis page.
    validation = validate_transmission_symptom(
        symptom=symptom,
        transmission_type=transmission_type,
    )
    if not validation.allowed:
        app.logger.warning(
            "Transmission mismatch during answer submission: selected=%s detected=%s terms=%s",
            validation.selected_transmission,
            validation.detected_transmission,
            validation.matched_terms,
        )
        return render_template(
            "transmission_warning.html",
            validation=validation,
            make=make,
            vehicle_model=vehicle_model,
            year=year,
            transmission_type=transmission_type,
            symptom=symptom,
            form_action="/predict",
        ), 400

    try:
        result = coordinator.complete_diagnosis(
            symptom=symptom,
            prediction=submitted_prediction,
            make=make,
            vehicle_model=vehicle_model,
            year=year,
            questions=questions,
            answers=answers,
            transmission_type=transmission_type
        )

        prediction = result["prediction"]
        confidence = result["confidence"]
        possible_cause = result["possible_cause"]
        recommended_action = result["recommended_action"]
        severity = result["severity"]
        cost_estimate = result["cost_estimate"]
        ai_explanation = result["ai_explanation"]

    except Exception:
        app.logger.exception("Final diagnosis workflow failed")
        return (
            "Unable to complete the diagnosis right now. "
            "Please try again or consult a qualified mechanic.",
            503
        )

    save_diagnosis({
        "make": make,
        "model": vehicle_model,
        "year": year,
        "transmission_type": transmission_type,
        "symptoms": symptom,
        "prediction": prediction,
        "confidence": confidence,
        "possible_cause": possible_cause,
        "recommended_action": recommended_action,
        "severity": severity,
        "repair_cost": cost_estimate["total_cost"] if cost_estimate else None,
        "ai_explanation": ai_explanation
    }, session["device_id"])

    return render_template(
        "interactive_results.html",
        symptom=symptom,
        prediction=prediction,
        make=make,
        vehicle_model=vehicle_model,
        year=year,
        transmission_type=transmission_type,
        questions=questions,
        answers=answers,
        confidence=confidence,
        possible_cause=possible_cause,
        recommended_action=recommended_action,
        severity=severity,
        cost_estimate=cost_estimate,
        ai_explanation_html=markdown.markdown(
            ai_explanation,
            extensions=["extra"]
        )
    )


# Download PDF diagnosis report
@app.route("/download-report", methods=["POST"])
def download_report():

    data = {
        "make": request.form.get("make", ""),
        "vehicle_model": request.form.get("vehicle_model", ""),
        "year": request.form.get("year", ""),
        "transmission_type": request.form.get("transmission_type", ""),
        "symptom": request.form.get("symptom", ""),
        "prediction": request.form.get("prediction", ""),
        "confidence": request.form.get("confidence", ""),
        "severity": request.form.get("severity", ""),
        "possible_cause": request.form.get("possible_cause", ""),
        "recommended_action": request.form.get("recommended_action", ""),
        "cost_estimate": request.form.get("cost_estimate", ""),
        "questions": request.form.getlist("questions"),
        "answers": request.form.getlist("answers"),
        "ai_explanation": request.form.get("ai_explanation", ""),
        "user_profile": get_user_profile()
    }

    if not all([
        data["make"],
        data["vehicle_model"],
        data["year"],
        data["symptom"],
        data["prediction"]
    ]):
        return "Missing report information.", 400

    pdf_buffer = generate_pdf_report(data)

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name="AutoFix_AI_Diagnosis_Report.pdf",
        mimetype="application/pdf"
    )


@app.route("/repair-shops")
def repair_shops():
    return render_template("repair_shops.html")



# Repair Shop Locator API
def _distance_km(lat1, lon1, lat2, lon2):
    """Calculate distance between two coordinates using the Haversine formula."""
    earth_radius_km = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return earth_radius_km * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _external_json_request(url, data=None, timeout=25):
    headers = {
        "User-Agent": "AutoFixAI-RepairShopLocator/1.0 (vehicle repair shop search)"
    }
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _geocode_repair_area(query):
    params = urllib.parse.urlencode({
        "q": query,
        "format": "json",
        "limit": 1,
        "countrycodes": "lk"
    })
    results = _external_json_request(
        f"https://nominatim.openstreetmap.org/search?{params}"
    )
    if not results:
        return None
    return {
        "lat": float(results[0]["lat"]),
        "lon": float(results[0]["lon"]),
        "display_name": results[0].get("display_name", query)
    }


@app.route("/api/repair-shops")
def api_repair_shops():
    """Find nearby vehicle repair shops using OpenStreetMap data."""
    try:
        radius = int(request.args.get("radius", 5000))
        radius = max(1000, min(radius, 20000))

        query = request.args.get("q", "").strip()
        lat_arg = request.args.get("lat")
        lon_arg = request.args.get("lon")

        if query:
            location = _geocode_repair_area(query)
            if not location:
                return jsonify({"error": "We couldn't find that area in Sri Lanka. Try a nearby town or city."}), 404
            center_lat = location["lat"]
            center_lon = location["lon"]
            location_name = location["display_name"].split(",")[0]
        elif lat_arg is not None and lon_arg is not None:
            center_lat = float(lat_arg)
            center_lon = float(lon_arg)
            if not (-90 <= center_lat <= 90 and -180 <= center_lon <= 180):
                return jsonify({"error": "Invalid location coordinates."}), 400
            location_name = "your current location"
        else:
            return jsonify({"error": "Enter an area or share your current location first."}), 400

        overpass_query = f"""
        [out:json][timeout:25];
        (
          node(around:{radius},{center_lat},{center_lon})["shop"="car_repair"];
          way(around:{radius},{center_lat},{center_lon})["shop"="car_repair"];
          relation(around:{radius},{center_lat},{center_lon})["shop"="car_repair"];
          node(around:{radius},{center_lat},{center_lon})["craft"="car_repair"];
          way(around:{radius},{center_lat},{center_lon})["craft"="car_repair"];
          relation(around:{radius},{center_lat},{center_lon})["craft"="car_repair"];
          node(around:{radius},{center_lat},{center_lon})["amenity"="car_repair"];
          way(around:{radius},{center_lat},{center_lon})["amenity"="car_repair"];
          relation(around:{radius},{center_lat},{center_lon})["amenity"="car_repair"];
          node(around:{radius},{center_lat},{center_lon})["shop"="tyres"];
          way(around:{radius},{center_lat},{center_lon})["shop"="tyres"];
          relation(around:{radius},{center_lat},{center_lon})["shop"="tyres"];
        );
        out center tags;
        """
        payload = urllib.parse.urlencode({"data": overpass_query}).encode("utf-8")
        osm_data = _external_json_request(
            "https://overpass-api.de/api/interpreter",
            data=payload,
            timeout=40
        )

        shops = []
        seen = set()
        for element in osm_data.get("elements", []):
            tags = element.get("tags", {})
            coords = element if "lat" in element and "lon" in element else element.get("center", {})
            if "lat" not in coords or "lon" not in coords:
                continue

            shop_lat = float(coords["lat"])
            shop_lon = float(coords["lon"])
            osm_type = element.get("type", "node")
            osm_id = element.get("id")
            unique_id = (osm_type, osm_id)
            if unique_id in seen:
                continue
            seen.add(unique_id)

            distance = _distance_km(center_lat, center_lon, shop_lat, shop_lon)
            if distance * 1000 > radius:
                continue

            name = tags.get("name") or tags.get("brand") or "Unnamed repair shop"
            category = "Tyre shop" if tags.get("shop") == "tyres" else "Vehicle repair"
            address_parts = [
                tags.get("addr:housenumber"),
                tags.get("addr:street"),
                tags.get("addr:suburb") or tags.get("addr:city") or tags.get("addr:town")
            ]
            address = ", ".join(part for part in address_parts if part) or "Address not listed"
            osm_url = f"https://www.openstreetmap.org/{osm_type}/{osm_id}"
            directions_url = (
                "https://www.google.com/maps/dir/?api=1&destination="
                f"{shop_lat},{shop_lon}"
            )

            shops.append({
                "name": name,
                "category": category,
                "address": address,
                "phone": tags.get("phone") or tags.get("contact:phone", ""),
                "website": tags.get("website") or tags.get("contact:website", ""),
                "lat": shop_lat,
                "lon": shop_lon,
                "distance_km": round(distance, 2),
                "osm_url": osm_url,
                "directions_url": directions_url
            })

        shops.sort(key=lambda shop: shop["distance_km"])
        return jsonify({
            "location": location_name,
            "center": {"lat": center_lat, "lon": center_lon},
            "shops": shops
        })

    except (ValueError, TypeError):
        return jsonify({"error": "Please enter a valid search radius or location."}), 400
    except Exception:
        app.logger.exception("Repair shop search failed")
        return jsonify({
            "error": "The repair shop service is temporarily unavailable. Please try again in a moment."
        }), 503


# Run application
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
