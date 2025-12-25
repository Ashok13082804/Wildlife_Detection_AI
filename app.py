import os
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from models import db, User, DetectionHistory, OrganismCache
from detection import WildlifeDetector
from info_service import OrganismInfoService
from dotenv import load_dotenv
from fpdf import FPDF
import io

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'wildlife-secret-321')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///wildlife.db'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16MB limit

db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Initialize detector and info service
detector = WildlifeDetector()
info_service = OrganismInfoService()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Create database tables
with app.app_context():
    db.create_all()

@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Invalid email or password')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if password != confirm_password:
            flash('Passwords do not match')
            return redirect(url_for('signup'))

        user_exists = User.query.filter_by(email=email).first()
        if user_exists:
            flash('Email already registered')
            return redirect(url_for('signup'))

        new_user = User(email=email, password=generate_password_hash(password, method='scrypt'))
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    if request.method == 'POST':
        # Handle searching or uploading
        organism_name = request.form.get('organism_search')
        
        if 'image' in request.files:
            file = request.files['image']
            if file and file.filename != '':
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Detect organism
                detection = detector.detect(filepath)
                return redirect(url_for('result', name=detection['label'], category=detection['category']))
        
        if organism_name:
            # We assume it's one of the categories for search-by-name
            # For simplicity, we just search Wikipedia
            return redirect(url_for('result', name=organism_name))

    return render_template('dashboard.html')

@app.route('/result/<name>')
@login_required
def result(name):
    category = request.args.get('category', 'Unknown')
    
    # Check cache first (case-insensitive search)
    name_key = name.lower()
    cached = OrganismCache.query.filter_by(name=name_key).first()
    
    if cached:
        info = cached.__dict__.copy() # Use copy to avoid modifying the model object directly
        # Convert string back to list for template
        if info.get('similar_species'):
            info['similar_species'] = info['similar_species'].split('|')
        else:
            info['similar_species'] = []
    else:
        # Fetch from Wikipedia
        info_data = info_service.get_info(name)
        if not info_data:
            flash(f"Could not find detailed information for '{name}'.")
            return redirect(url_for('dashboard'))
        
        # Determine category if unknown
        if category == 'Unknown':
             info_text = (info_data['summary'] + info_data['habitat']).lower()
             if 'bird' in info_text or 'wings' in info_text: category = 'Bird'
             elif 'insect' in info_text or 'ant' in info_text or 'bee' in info_text: category = 'Insect'
             else: category = 'Animal'

        # Cache the result with a lowercase key for consistent lookup
        new_cache = OrganismCache(
            name=name_key,
            scientific_name=info_data['scientific_name'],
            category=category,
            habitat=info_data['habitat'],
            characteristics=info_data['physical_characteristics'],
            lifespan=info_data['lifespan'],
            behavior=info_data['behavior'],
            food_habits=info_data['food_habits'],
            distribution=info_data['distribution'],
            diet_type=info_data['diet_type'],
            ecological_role=info_data['ecological_role'],
            benefits=info_data['benefits'],
            harmful_effects=info_data['harmful_effects'],
            similar_species="|".join(info_data['similar_species'])
        )
        db.session.add(new_cache)
        
        # Save history for user
        history = DetectionHistory(
            user_id=current_user.id,
            organism_name=name,
            category=category
        )
        db.session.add(history)
        db.session.commit()
        
        info = info_data
        info['category'] = category

    return render_template('result.html', info=info)

@app.route('/download_pdf/<name>')
@login_required
def download_pdf(name):
    # Fetch from cache using normalized name
    name_key = name.lower()
    organism = OrganismCache.query.filter_by(name=name_key).first()
    if not organism:
        flash("Record not found for PDF generation.")
        return redirect(url_for('dashboard'))

    pdf = FPDF()
    pdf.add_page()
    
    def clean_text(text):
        if not text: return ""
        return text.encode('latin-1', 'ignore').decode('latin-1')

    # Title
    pdf.set_font("Arial", 'B', 24)
    pdf.set_text_color(46, 204, 113) # Primary color
    pdf.cell(0, 20, clean_text(organism.name.upper()), ln=True, align='C')
    
    # Scientific Name
    pdf.set_font("Arial", 'I', 14)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 10, clean_text(f"Scientific Name: {organism.scientific_name}"), ln=True, align='C')
    
    pdf.ln(10)
    
    # Content Sections
    sections = [
        ("Category", organism.category),
        ("Natural Habitat", organism.habitat),
        ("Geographical Distribution", organism.distribution),
        ("Physical Characteristics", organism.characteristics),
        ("Lifespan", organism.lifespan),
        ("Behavior & Lifestyle", organism.behavior),
        ("Food Habits", organism.food_habits),
        ("Diet Type", organism.diet_type),
        ("Ecological Role", organism.ecological_role),
        ("Benefits", organism.benefits),
        ("Risks/Harmful Effects", organism.harmful_effects),
    ]
    
    for title, content in sections:
        pdf.set_font("Arial", 'B', 12)
        pdf.set_text_color(52, 152, 219) # Secondary color
        pdf.cell(0, 10, title, ln=True)
        
        pdf.set_font("Arial", '', 10)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 6, clean_text(content))
        pdf.ln(5)

    # Output to a bytes buffer
    output = io.BytesIO()
    pdf_output = pdf.output()
    output.write(pdf_output)
    output.seek(0)

    return send_file(
        output,
        as_attachment=True,
        download_name=f"{name.replace(' ', '_')}_report.pdf",
        mimetype='application/pdf'
    )

if __name__ == '__main__':
    app.run(debug=True, port=5001)
