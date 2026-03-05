from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
from flask_mysqldb import MySQL
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import joblib
import numpy as np
from datetime import datetime

app = Flask(__name__)
app.secret_key = "carval_secret_2024"   # change in production

# ── MySQL Config ──────────────────────────────────────────────
app.config['MYSQL_HOST']     = 'localhost'
app.config['MYSQL_USER']     = 'root'          # your MySQL username
app.config['MYSQL_PASSWORD'] = '----'              # your MySQL password
app.config['MYSQL_DB']       = 'cars'
app.config['MYSQL_CURSORCLASS'] = 'DictCursor'

mysql = MySQL(app)

# ── Load ML Model ─────────────────────────────────────────────
data            = joblib.load("model.pkl")
model           = data["model"]
le_fuel         = data["fuel_encoder"]
le_transmission = data["transmission_encoder"]
le_owner        = data["owner_encoder"]

# ── Login Required Decorator ──────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────────────────────────────────────────
# AUTH ROUTES
# ─────────────────────────────────────────────────────────────

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('index'))
    if request.method == 'POST':
        name     = request.form['name'].strip()
        email    = request.form['email'].strip().lower()
        password = request.form['password']
        confirm  = request.form['confirm_password']

        if password != confirm:
            flash('Passwords do not match.', 'error')
            return render_template('register.html')

        cur = mysql.connection.cursor()
        cur.execute("SELECT id FROM users WHERE email = %s", (email,))
        existing = cur.fetchone()
        if existing:
            flash('Email already registered. Please login.', 'error')
            cur.close()
            return render_template('register.html')

        hashed = generate_password_hash(password)
        cur.execute(
            "INSERT INTO users (name, email, password, created_at) VALUES (%s, %s, %s, %s)",
            (name, email, hashed, datetime.now())
        )
        mysql.connection.commit()
        cur.close()
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('index'))
    if request.method == 'POST':
        email    = request.form['email'].strip().lower()
        password = request.form['password']

        cur = mysql.connection.cursor()
        cur.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cur.fetchone()

        if user and check_password_hash(user['password'], password):
            session['user_id']   = user['id']
            session['user_name'] = user['name']
            session['user_email']= user['email']

            # Log login activity
            cur.execute(
                "INSERT INTO login_logs (user_id, login_time, ip_address) VALUES (%s, %s, %s)",
                (user['id'], datetime.now(), request.remote_addr)
            )
            mysql.connection.commit()
            cur.close()
            flash(f"Welcome back, {user['name']}! 👋", 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid email or password.', 'error')
            cur.close()

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


# ─────────────────────────────────────────────────────────────
# MAIN / PREDICT
# ─────────────────────────────────────────────────────────────

@app.route('/')
@login_required
def index():
    return render_template('index.html',
        fuel_options         = list(le_fuel.classes_),
        transmission_options = list(le_transmission.classes_),
        owner_options        = list(le_owner.classes_),
    )


@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        year         = int(request.form['year'])
        km_driven    = int(request.form['km_driven'])
        fuel         = request.form['fuel']
        transmission = request.form['transmission']
        owner        = request.form['owner']

        fuel_enc         = le_fuel.transform([fuel])[0]
        transmission_enc = le_transmission.transform([transmission])[0]
        owner_enc        = le_owner.transform([owner])[0]

        features = np.array([[year, km_driven, fuel_enc, transmission_enc, owner_enc]])
        price    = model.predict(features)[0]
        price_formatted = f"₹ {price:,.0f}"

        age = 2024 - year
        if age <= 3 and km_driven < 30000:
            condition, cond_class = "Excellent", "excellent"
        elif age <= 6 and km_driven < 70000:
            condition, cond_class = "Good", "good"
        elif age <= 10 and km_driven < 120000:
            condition, cond_class = "Fair", "fair"
        else:
            condition, cond_class = "High Usage", "poor"

        # ── Save prediction to DB ──
        cur = mysql.connection.cursor()
        cur.execute("""
            INSERT INTO predictions
              (user_id, year, km_driven, fuel, transmission, owner, predicted_price, condition_label, predicted_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            session['user_id'], year, km_driven, fuel, transmission,
            owner, round(float(price), 2), condition, datetime.now()
        ))
        mysql.connection.commit()
        cur.close()

        return jsonify({
            "success": True, "price": price_formatted,
            "raw_price": round(float(price), 2), "condition": condition,
            "cond_class": cond_class, "year": year,
            "km_driven": f"{km_driven:,}", "fuel": fuel,
            "transmission": transmission, "owner": owner,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


# ─────────────────────────────────────────────────────────────
# CONTACT
# ─────────────────────────────────────────────────────────────

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name    = request.form['name'].strip()
        email   = request.form['email'].strip().lower()
        subject = request.form['subject'].strip()
        message = request.form['message'].strip()

        cur = mysql.connection.cursor()
        cur.execute("""
            INSERT INTO contact_messages (name, email, subject, message, submitted_at)
            VALUES (%s, %s, %s, %s, %s)
        """, (name, email, subject, message, datetime.now()))
        mysql.connection.commit()
        cur.close()

        flash('Your message has been sent! We will get back to you soon.', 'success')
        return redirect(url_for('contact'))

    return render_template('contact.html')


if __name__ == '__main__':
    app.run(debug=True)