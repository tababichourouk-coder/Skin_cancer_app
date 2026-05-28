from flask import Flask, render_template, request, redirect, session, flash
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import mysql.connector

# ── Compatibility patch for loading Keras 3.x model in Keras 2.10.x ────────────
import h5py
import json
import keras
from keras.models import model_from_config
from keras.mixed_precision import Policy

# 1. Patch Base Layer __init__ to drop Keras 3.x specific kwargs (e.g. quantization_config)
import keras.engine.base_layer as _bl
_orig_base_layer_init = _bl.Layer.__init__
def _patched_base_layer_init(self, *args, **kwargs):
    kwargs.pop('quantization_config', None)
    _orig_base_layer_init(self, *args, **kwargs)
_bl.Layer.__init__ = _patched_base_layer_init

# 2. Define DTypePolicy compatibility class
class DTypePolicy(Policy):
    def __init__(self, name='float32', *args, **kwargs):
        if isinstance(name, dict):
            name = name.get('name', 'float32')
        super().__init__(name)

def load_keras3_model_in_keras2(filepath):
    # Read config from HDF5
    with h5py.File(filepath, 'r') as f:
        model_config_bytes = f.attrs.get('model_config')
        if model_config_bytes is None:
            raise ValueError("No model_config found in the HDF5 file.")
        
        if isinstance(model_config_bytes, bytes):
            model_config_str = model_config_bytes.decode('utf-8')
        else:
            model_config_str = model_config_bytes

        config = json.loads(model_config_str)

    # Translate Keras 3 structure to Keras 2 structure
    if "config" in config and "layers" in config["config"]:
        for layer in config["config"]["layers"]:
            inbound_nodes = layer.get("inbound_nodes", [])
            new_inbound_nodes = []
            for node in inbound_nodes:
                if isinstance(node, dict) and "args" in node:
                    new_node = []
                    for arg in node["args"]:
                        if isinstance(arg, dict) and arg.get("class_name") == "__keras_tensor__":
                            kh = arg["config"].get("keras_history", [])
                            if len(kh) >= 3:
                                new_node.append([kh[0], kh[1], kh[2], {}])
                    new_inbound_nodes.append(new_node)
                else:
                    new_inbound_nodes.append(node)
            layer["inbound_nodes"] = new_inbound_nodes

            # Fix layer config parameters
            if "config" in layer:
                l_cfg = layer["config"]
                if layer["class_name"] == "InputLayer":
                    if "batch_shape" in l_cfg:
                        l_cfg["batch_input_shape"] = l_cfg.pop("batch_shape")
                    l_cfg.pop("optional", None)
                
                if isinstance(l_cfg.get("dtype"), dict) and "config" in l_cfg["dtype"]:
                    l_cfg["dtype"] = l_cfg["dtype"]["config"].get("name", "float32")

    # Build model architecture and load weights
    model = model_from_config(config, custom_objects={'DTypePolicy': DTypePolicy})
    model.load_weights(filepath)
    return model
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.secret_key = "secret"

UPLOAD_FOLDER = "static/uploads/"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Auto-create required directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained model
try:
    model = load_keras3_model_in_keras2("model/vgg16_skin_cancer.h5")
    print("[OK] Model loaded successfully")
except Exception as e:
    print(f"[WARNING] Error loading model: {e}")
    model = None

# Connexion MySQL
try:
    db = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="skin_cancer_db"
    )
    cursor = db.cursor(dictionary=True)
    print("[OK] Database connected successfully")
except mysql.connector.Error as e:
    print(f"[WARNING] Database connection error: {e}")
    print("  Make sure MySQL is running and 'skin_cancer_db' database exists.")
    print("  Run database.sql in phpMyAdmin to create the database.")
    db = None
    cursor = None


def get_db():
    """Ensure database connection is alive, reconnect if needed."""
    global db, cursor
    try:
        if db is None:
            db = mysql.connector.connect(
                host="localhost",
                user="root",
                password="",
                database="skin_cancer_db"
            )
        else:
            db.ping(reconnect=True, attempts=3, delay=1)
        cursor = db.cursor(dictionary=True)
    except mysql.connector.Error as e:
        print(f"[WARNING] Database reconnection failed: {e}")
        raise
    return db, cursor


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = request.form["username"]
        pwd = request.form["password"]

        try:
            conn, cur = get_db()
            cur.execute("SELECT * FROM users WHERE username=%s AND password=%s", (user, pwd))
            result = cur.fetchone()
        except Exception:
            flash("Erreur de connexion à la base de données", "danger")
            return render_template("login.html")

        if result:
            session["user"] = user
            flash("Login réussi ✓", "success")
            return redirect("/dashboard")
        else:
            flash("Erreur login ✗", "danger")

    return render_template("login.html")


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    stats = {"total": 0, "malignant": 0, "benign": 0}
    try:
        conn, cur = get_db()
        cur.execute("SELECT COUNT(*) as total FROM patients")
        stats["total"] = cur.fetchone()["total"]
        cur.execute("SELECT COUNT(*) as count FROM patients WHERE result='Malignant'")
        stats["malignant"] = cur.fetchone()["count"]
        cur.execute("SELECT COUNT(*) as count FROM patients WHERE result='Benign'")
        stats["benign"] = cur.fetchone()["count"]
    except Exception:
        pass

    return render_template("dashboard.html", stats=stats)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        try:
            if model is None:
                flash("Le modèle IA n'est pas chargé", "danger")
                return redirect("/predict")

            name = request.form["name"]
            age = request.form["age"]
            file = request.files["image"]

            if file.filename == "":
                flash("Veuillez choisir une image", "warning")
                return redirect("/predict")

            # Secure the filename
            filename = file.filename.replace(" ", "_")
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(path)

            img = image.load_img(path, target_size=(224, 224))
            img = image.img_to_array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            pred = model.predict(img)[0][0]
            result = "Malignant" if pred > 0.5 else "Benign"

            try:
                conn, cur = get_db()
                cur.execute("""
                    INSERT INTO patients (name, age, result, probability, image_path)
                    VALUES (%s,%s,%s,%s,%s)
                """, (name, age, result, float(pred), path))
                conn.commit()
            except Exception as e:
                print(f"[WARNING] Database insert error: {e}")

            flash("Analyse reussie", "success")

            return render_template("result.html",
                                   result=result,
                                   prob=round(pred * 100, 2),
                                   img=path,
                                   name=name,
                                   age=age)

        except Exception as e:
            print(f"[WARNING] Prediction error: {e}")
            flash("Erreur systeme", "danger")
            return redirect("/predict")

    return render_template("predict.html")


@app.route("/patients")
def patients():
    if "user" not in session:
        return redirect("/")

    data = []
    try:
        conn, cur = get_db()
        cur.execute("SELECT * FROM patients ORDER BY created_at DESC")
        data = cur.fetchall()
    except Exception as e:
        print(f"[WARNING] Patient fetch error: {e}")
        flash("Erreur de chargement des patients", "danger")

    return render_template("patients.html", patients=data)


@app.route("/logout")
def logout():
    session.clear()
    flash("Déconnecté", "info")
    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)