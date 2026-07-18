import os
import multiprocessing
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from models import db, User, DetectionHistory, OrganismCache, ChatHistory
# Heavy AI/RAG modules are lazy-loaded below
from pdf_generator import PDFReportGenerator
from dotenv import load_dotenv

# Fix: prevent semaphore leaks from PyTorch/YOLO multiprocessing workers
# on macOS with Python 3.14 when Flask's debug reloader forks the process
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # already set

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'wildlife-secret-premium-2026')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///wildlife_offline.db'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024 # 32MB limit

db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('knowledge_base', exist_ok=True)

# Lazy-loading wrappers for heavy ML modules
_detector = None
_rag_system = None

def get_detector():
    global _detector
    if _detector is None:
        print("⚡ Loading Wildlife Detection Model (YOLOv8 + ResNet50)...")
        from detection import WildlifeDetector
        _detector = WildlifeDetector()
        print("✅ Wildlife Detection Model loaded successfully!")
    return _detector

def get_rag_system():
    global _rag_system
    if _rag_system is None:
        print("⚡ Loading RAG System (Sentence-Transformers + ChromaDB)...")
        from rag import RAGSystem
        _rag_system = RAGSystem()
        print("✅ RAG System loaded successfully!")
    return _rag_system

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

with app.app_context():
    db.create_all()

@app.route('/')
def index():
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Invalid email or password', 'error')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return redirect(url_for('signup'))
            
        new_user = User(email=email, password=generate_password_hash(password, method='scrypt'))
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please login.', 'success')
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
        organism_search = request.form.get('organism_search')
        enhance = request.form.get('enhance') == 'on'
        
        # 1. Handle Image Upload Detection
        if 'image' in request.files:
            file = request.files['image']
            if file and file.filename != '':
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Run the offline AI pipeline
                result = get_detector().detect(filepath, app.config['UPLOAD_FOLDER'], filename, enhance_img=enhance)
                
                # Save to history
                history = DetectionHistory(
                    user_id=current_user.id,
                    organism_name=result['main_label'],
                    category=result['category'],
                    confidence=result['confidence'],
                    image_path=filename,
                    processed_path=result['processed_image'],
                    heatmap_path=result['heatmap_image']
                )
                db.session.add(history)
                db.session.commit()
                
                _ensure_organism_cache(result['main_label'], result['category'])
                
                return redirect(url_for('view_result', detection_id=history.id))
        
        # 2. Handle Text Search
        if organism_search:
            name = organism_search.title()
            history = DetectionHistory(
                user_id=current_user.id,
                organism_name=name,
                category='Unknown',
                confidence=1.0
            )
            db.session.add(history)
            db.session.commit()
            
            _ensure_organism_cache(name, 'Unknown')
            return redirect(url_for('view_result', detection_id=history.id))

    # GET Dashboard
    recent_history = DetectionHistory.query.filter_by(user_id=current_user.id).order_by(DetectionHistory.id.desc()).limit(5).all()
    return render_template('dashboard.html', recent_history=recent_history)

def _ensure_organism_cache(name, category):
    """Ensures a structured entry exists in the local database for offline processing."""
    name_key = name.lower()
    cached = OrganismCache.query.filter_by(name=name_key).first()
    
    # Self-healing cache: if it is missing or has default placeholders, fetch and update it
    if not cached or cached.scientific_name == "Unknown (Offline)" or cached.habitat == "Analyzed via offline RAG":
        bio_data = _fetch_biological_details(name, category)
        
        # Re-query right before insert to minimize race window
        cached = OrganismCache.query.filter_by(name=name_key).first()
        if not cached:
            cached = OrganismCache(name=name_key, common_name=name)
            db.session.add(cached)
            
        cached.scientific_name = bio_data.get('scientific_name', cached.scientific_name)
        cached.category = category
        cached.kingdom = bio_data.get('kingdom', cached.kingdom)
        cached.phylum = bio_data.get('phylum', cached.phylum)
        cached.class_name = bio_data.get('class_name', cached.class_name)
        cached.order = bio_data.get('order', cached.order)
        cached.family = bio_data.get('family', cached.family)
        cached.genus = bio_data.get('genus', cached.genus)
        cached.species = bio_data.get('species', cached.species)
        cached.habitat = bio_data.get('habitat', cached.habitat)
        cached.characteristics = bio_data.get('characteristics', cached.characteristics)
        cached.lifespan = bio_data.get('lifespan', cached.lifespan)
        cached.behavior = bio_data.get('behavior', cached.behavior)
        cached.food_habits = bio_data.get('food_habits', cached.food_habits)
        cached.diet_type = bio_data.get('diet_type', cached.diet_type)
        cached.iucn_status = bio_data.get('iucn_status', cached.iucn_status)
        cached.population_trend = bio_data.get('population_trend', cached.population_trend)
        cached.threats = bio_data.get('threats', cached.threats)
        cached.fun_facts = bio_data.get('fun_facts', cached.fun_facts)
        
        from sqlalchemy.exc import IntegrityError
        try:
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            # If inserted in parallel, merge fields in-place
            cached = OrganismCache.query.filter_by(name=name_key).first()
            if cached:
                cached.scientific_name = bio_data.get('scientific_name', cached.scientific_name)
                cached.category = category
                cached.kingdom = bio_data.get('kingdom', cached.kingdom)
                cached.phylum = bio_data.get('phylum', cached.phylum)
                cached.class_name = bio_data.get('class_name', cached.class_name)
                cached.order = bio_data.get('order', cached.order)
                cached.family = bio_data.get('family', cached.family)
                cached.genus = bio_data.get('genus', cached.genus)
                cached.species = bio_data.get('species', cached.species)
                cached.habitat = bio_data.get('habitat', cached.habitat)
                cached.characteristics = bio_data.get('characteristics', cached.characteristics)
                cached.lifespan = bio_data.get('lifespan', cached.lifespan)
                cached.behavior = bio_data.get('behavior', cached.behavior)
                cached.food_habits = bio_data.get('food_habits', cached.food_habits)
                cached.diet_type = bio_data.get('diet_type', cached.diet_type)
                cached.iucn_status = bio_data.get('iucn_status', cached.iucn_status)
                cached.population_trend = bio_data.get('population_trend', cached.population_trend)
                cached.threats = bio_data.get('threats', cached.threats)
                cached.fun_facts = bio_data.get('fun_facts', cached.fun_facts)
                db.session.commit()

def _fetch_biological_details(name, category):
    """Fetches biological details using local files, local Ollama RAG, or Wikipedia fallback (when online)."""
    # 1. Start with the local file parser as base
    data = _parse_offline_files_for_animal(name, category)
    
    ollama_success = False
    # 2. Try Ollama if it is running
    try:
        rag = get_rag_system()
        if rag.is_ollama_running():
            print(f"🧬 Querying local Ollama for structured biological details on {name}...")
            # Query similarity database for any relevant context
            docs = rag.vector_store.similarity_search(name, k=2)
            context = "\n\n".join([d.page_content for d in docs])
            
            prompt = f"""You are a scientific database populator. Based on the local knowledge base context provided, extract the biological details for the organism "{name}". 
If the context does not contain all details, use your general biological knowledge to populate them accurately.

Context:
{context}

Return ONLY a raw JSON object (do not wrap it in ```json blocks, do not add any comments or extra text) containing these exact keys:
- scientific_name (binomial nomenclature)
- kingdom (default to "Animalia")
- phylum (default to "Chordata")
- class_name (e.g. "Mammalia", "Aves", "Insecta")
- order
- family
- genus
- species
- habitat
- characteristics
- lifespan
- behavior
- food_habits
- diet_type (e.g. "Carnivore", "Herbivore", "Omnivore")
- iucn_status (e.g. "Endangered", "Vulnerable", "Least Concern")
- population_trend (e.g. "Decreasing", "Stable", "Increasing")
- threats
- fun_facts
"""
            import requests
            response = requests.post("http://localhost:11434/api/generate", json={
                "model": rag.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1
                }
            }, timeout=8)
            
            if response.status_code == 200:
                result_text = response.json().get("response", "").strip()
                # Find the first '{' and last '}' to extract JSON block cleanly
                start_idx = result_text.find('{')
                end_idx = result_text.rfind('}')
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    json_str = result_text[start_idx:end_idx+1]
                    import json
                    ollama_data = json.loads(json_str)
                    for key in data:
                        if key in ollama_data and ollama_data[key]:
                            data[key] = str(ollama_data[key]).strip()
                    ollama_success = True
                    print(f"✅ Successfully retrieved structured biological details from local Ollama for {name}.")
    except Exception as e:
        print(f"⚠️ Could not refine biological data via Ollama: {e}")
        
    # 3. If Ollama is not running or failed, try Wikipedia API as an online fallback
    if not ollama_success:
        try:
            print(f"🌐 Ollama offline/failed. Attempting Wikipedia fallback search for {name}...")
            from info_service import OrganismInfoService
            wiki_service = OrganismInfoService()
            wiki_data = wiki_service.get_info(name)
            
            if wiki_data:
                if wiki_data.get('scientific_name') and wiki_data['scientific_name'] != "N/A":
                    data['scientific_name'] = wiki_data['scientific_name']
                    parts = wiki_data['scientific_name'].split()
                    if len(parts) >= 2:
                        data['genus'] = parts[0]
                        data['species'] = parts[1]
                
                if wiki_data.get('habitat') and wiki_data['habitat'] != "N/A":
                    data['habitat'] = wiki_data['habitat'][:500]
                if wiki_data.get('physical_characteristics') and wiki_data['physical_characteristics'] != "N/A":
                    data['characteristics'] = wiki_data['physical_characteristics'][:500]
                if wiki_data.get('lifespan') and wiki_data['lifespan'] != "N/A":
                    data['lifespan'] = wiki_data['lifespan'][:100]
                if wiki_data.get('behavior') and wiki_data['behavior'] != "N/A":
                    data['behavior'] = wiki_data['behavior'][:500]
                if wiki_data.get('food_habits') and wiki_data['food_habits'] != "N/A":
                    data['food_habits'] = wiki_data['food_habits'][:500]
                if wiki_data.get('diet_type'):
                    data['diet_type'] = wiki_data['diet_type']
                if wiki_data.get('harmful_effects') and wiki_data['harmful_effects'] != "N/A":
                    data['threats'] = wiki_data['harmful_effects'][:500]
                if wiki_data.get('summary') and wiki_data['summary'] != "N/A":
                    data['fun_facts'] = wiki_data['summary'][:500]
                    
                print(f"✅ Successfully retrieved structured biological details from Wikipedia for {name}.")
        except Exception as e:
            print(f"⚠️ Wikipedia fallback failed: {e}")
            
    return data

def _parse_offline_files_for_animal(name, category):
    """Fallback scanner that parses files in knowledge_base/ for animal details and loads pre-populated database entries."""
    data = {
        "scientific_name": "Unknown (Offline)",
        "kingdom": "Animalia",
        "phylum": "Chordata",
        "class_name": "Mammalia" if category.lower() not in ['bird', 'insect'] else ("Aves" if category.lower() == 'bird' else "Insecta"),
        "order": "Unknown",
        "family": "Unknown",
        "genus": "Unknown",
        "species": "Unknown",
        "habitat": "Forests, grasslands, and swamps.",
        "characteristics": "Territorial and generally solitary.",
        "lifespan": "Varies",
        "behavior": "See AI Chat for details.",
        "food_habits": "Preys on typical prey in their native regions.",
        "diet_type": "Unknown",
        "iucn_status": "Data Deficient",
        "population_trend": "Unknown",
        "threats": "Habitat loss, climate change",
        "fun_facts": f"The {name} is a fascinating organism with unique ecological adaptations."
    }
    
    # Common wildlife dictionary for offline fallback
    wildlife_database = {
        "tiger": {
            "scientific_name": "Panthera tigris",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class_name": "Mammalia",
            "order": "Carnivora",
            "family": "Felidae",
            "genus": "Panthera",
            "species": "Panthera tigris",
            "habitat": "Tropical rainforests, evergreen forests, mangrove swamps, grasslands, and savannas.",
            "characteristics": "Largest living cat species, territorial, solitary, recognizable orange coat with black stripes.",
            "lifespan": "10 - 15 years in the wild",
            "behavior": "Solitary apex predator, strong swimmer, territorial patrol.",
            "food_habits": "Primarily feeds on large ungulates like deer, wild boars, and water buffalo.",
            "diet_type": "Carnivore",
            "iucn_status": "Endangered",
            "population_trend": "Decreasing",
            "threats": "Poaching for fur and body parts, habitat fragmentation, human-wildlife conflict.",
            "fun_facts": "A tiger's roar can be heard up to 3 kilometers away, and no two tigers have the same stripe patterns!"
        },
        "butterfly": {
            "scientific_name": "Danaus plexippus",
            "kingdom": "Animalia",
            "phylum": "Arthropoda",
            "class_name": "Insecta",
            "order": "Lepidoptera",
            "family": "Nymphalidae",
            "genus": "Danaus",
            "species": "Danaus plexippus",
            "habitat": "Fields, meadows, gardens, forests, and agricultural areas.",
            "characteristics": "Four wings with vibrant orange and black patterns, black body with white spots.",
            "lifespan": "2 - 6 weeks (up to 8 months for migratory generations)",
            "behavior": "Diurnal, nectar-feeding, famous for long-distance seasonal migrations.",
            "food_habits": "Nectar from flowers. Caterpillar phase feeds exclusively on milkweed leaves.",
            "diet_type": "Herbivore",
            "iucn_status": "Vulnerable",
            "population_trend": "Decreasing",
            "threats": "Habitat destruction, pesticide usage, decline of milkweed plants.",
            "fun_facts": "Monarch butterflies can navigate using a solar compass and the Earth's magnetic field to travel thousands of miles to Mexico every winter!"
        },
        "monarch butterfly": {
            "scientific_name": "Danaus plexippus",
            "kingdom": "Animalia",
            "phylum": "Arthropoda",
            "class_name": "Insecta",
            "order": "Lepidoptera",
            "family": "Nymphalidae",
            "genus": "Danaus",
            "species": "Danaus plexippus",
            "habitat": "Fields, meadows, gardens, forests, and agricultural areas.",
            "characteristics": "Four wings with vibrant orange and black patterns, black body with white spots.",
            "lifespan": "2 - 6 weeks (up to 8 months for migratory generations)",
            "behavior": "Diurnal, nectar-feeding, famous for long-distance seasonal migrations.",
            "food_habits": "Nectar from flowers. Caterpillar phase feeds exclusively on milkweed leaves.",
            "diet_type": "Herbivore",
            "iucn_status": "Vulnerable",
            "population_trend": "Decreasing",
            "threats": "Habitat destruction, pesticide usage, decline of milkweed plants.",
            "fun_facts": "Monarch butterflies can navigate using a solar compass and the Earth's magnetic field to travel thousands of miles to Mexico every winter!"
        },
        "eagle": {
            "scientific_name": "Aquila chrysaetos",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class_name": "Aves",
            "order": "Accipitriformes",
            "family": "Accipitridae",
            "genus": "Aquila",
            "species": "Aquila chrysaetos",
            "habitat": "Open and semi-open mountainous areas, canyons, and cliffs.",
            "characteristics": "Large bird of prey, massive wingspan, sharp hooked beak, powerful talons, golden-brown plumage.",
            "lifespan": "15 - 20 years in the wild",
            "behavior": "Diurnal hunter, nests on high cliffs or tall trees (eyries), lifelong monogamous pairs.",
            "food_habits": "Preys on small to medium-sized mammals like rabbits, hares, and ground squirrels.",
            "diet_type": "Carnivore",
            "iucn_status": "Least Concern",
            "population_trend": "Stable",
            "threats": "Lead poisoning from carcasses, powerline collisions, illegal shooting.",
            "fun_facts": "Eagles have extraordinary vision—they can spot a rabbit from over 3.2 kilometers away while flying!"
        },
        "elephant": {
            "scientific_name": "Elephas maximus",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class_name": "Mammalia",
            "order": "Proboscidea",
            "family": "Elephantidae",
            "genus": "Elephas",
            "species": "Elephas maximus",
            "habitat": "Forests, grasslands, marshes, and scrub forests.",
            "characteristics": "Huge size, large ears, long muscular trunk, thick grey skin, ivory tusks in males.",
            "lifespan": "60 - 70 years",
            "behavior": "Highly social matriarchal herds, communicative, emotional intelligence.",
            "food_habits": "Consumes grasses, bark, roots, leaves, and agricultural crops.",
            "diet_type": "Herbivore",
            "iucn_status": "Endangered",
            "population_trend": "Decreasing",
            "threats": "Habitat loss, fragmentation, poaching for ivory, human-elephant conflicts.",
            "fun_facts": "Elephants are the largest land mammals, and their trunks contain over 40,000 individual muscles!"
        },
        "bear": {
            "scientific_name": "Ursus arctos",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class_name": "Mammalia",
            "order": "Carnivora",
            "family": "Ursidae",
            "genus": "Ursus",
            "species": "Ursus arctos",
            "habitat": "Forests, mountains, tundra, and river valleys.",
            "characteristics": "Large muscular build, shaggy fur, non-retractable claws, short tail, excellent sense of smell.",
            "lifespan": "20 - 30 years",
            "behavior": "Solitary, hibernates in winter, highly protective of cubs.",
            "food_habits": "Extremely varied—berries, roots, grasses, fish (salmon), insects, and small mammals.",
            "diet_type": "Omnivore",
            "iucn_status": "Least Concern",
            "population_trend": "Stable",
            "threats": "Habitat fragmentation, hunting, human-bear encounters.",
            "fun_facts": "Bears can run up to 48 km/h and have a sense of smell seven times stronger than a bloodhound!"
        },
        "zebra": {
            "scientific_name": "Equus quagga",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class_name": "Mammalia",
            "order": "Perissodactyla",
            "family": "Equidae",
            "genus": "Equus",
            "species": "Equus quagga",
            "habitat": "Treeless grasslands and savanna woodlands.",
            "characteristics": "Horse-like body, signature black and white vertical stripe pattern, upright mane.",
            "lifespan": "20 - 25 years",
            "behavior": "Harem-based social structures, migrations in large herds, alert sentinel system.",
            "food_habits": "Primarily coarse grasses, leaves, and twigs.",
            "diet_type": "Herbivore",
            "iucn_status": "Near Threatened",
            "population_trend": "Decreasing",
            "threats": "Habitat loss, competition with domestic livestock, poaching for skins.",
            "fun_facts": "No two zebras have the same stripe pattern, and their stripes act as a natural insect repellent and thermal regulator!"
        },
        "giraffe": {
            "scientific_name": "Giraffa camelopardalis",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class_name": "Mammalia",
            "order": "Artiodactyla",
            "family": "Giraffidae",
            "genus": "Giraffa",
            "species": "Giraffa camelopardalis",
            "habitat": "Savannas, grasslands, and open woodlands.",
            "characteristics": "Extremely long neck and legs, spotted coat pattern, horn-like ossicones on the head.",
            "lifespan": "20 - 25 years",
            "behavior": "Loose social groups, diurnal, highly vigilant.",
            "food_habits": "Browsers feeding on leaves, buds, and branches, especially Acacia trees.",
            "diet_type": "Herbivore",
            "iucn_status": "Vulnerable",
            "population_trend": "Decreasing",
            "threats": "Habitat loss, civil unrest, ecological changes, poaching.",
            "fun_facts": "Giraffes are the tallest mammals on Earth, and their tongues are up to 45 cm long and bluish-black to prevent sunburn!"
        }
    }
    
    name_lower = name.lower().strip()
    # Check if name is in the predefined wildlife database
    for db_key, db_vals in wildlife_database.items():
        if db_key in name_lower or name_lower in db_key:
            data.update(db_vals)
            break
            
    import glob
    import re
    kb_dir = "knowledge_base"
    
    for file_path in glob.glob(os.path.join(kb_dir, "*")):
        if not os.path.isfile(file_path):
            continue
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                
            first_line = content.split('\n')[0] if content else ""
            if name_lower in file_path.lower() or name_lower in first_line.lower() or name_lower in content.lower()[:200]:
                lines = content.split('\n')
                
                # Extract scientific name if not already set by DB
                if data["scientific_name"] == "Unknown (Offline)":
                    sci_match = re.search(r'\(([^)]+)\)', first_line)
                    if sci_match:
                        parts = sci_match.group(1).split()
                        if len(parts) >= 2:
                            data["scientific_name"] = " ".join(parts[:2])
                            data["genus"] = parts[0]
                            data["species"] = parts[1]
                
                # Line parsing
                for line in lines:
                    line = line.strip()
                    if ":" in line:
                        key, val = line.split(":", 1)
                        key = key.strip().lower()
                        val = val.strip()
                        if key == "habitat":
                            data["habitat"] = val
                        elif key == "lifespan":
                            data["lifespan"] = val
                        elif key == "diet":
                            data["diet_type"] = val
                            data["food_habits"] = f"Primarily eats {val.lower()} diet."
                        elif key in ["conservation status", "iucn status"]:
                            data["iucn_status"] = val
                        elif key == "threats":
                            data["threats"] = val
                        elif key == "behavior":
                            data["behavior"] = val
                        elif key == "fun facts":
                            data["fun_facts"] = val
                break
        except Exception as e:
            print(f"Error parsing offline file {file_path}: {e}")
            
    return data

@app.route('/result/<int:detection_id>')
@login_required
def view_result(detection_id):
    detection = DetectionHistory.query.get_or_404(detection_id)
    if detection.user_id != current_user.id:
        return redirect(url_for('dashboard'))
        
    organism = OrganismCache.query.filter_by(name=detection.organism_name.lower()).first()
    chats = ChatHistory.query.filter_by(detection_id=detection_id).order_by(ChatHistory.id.asc()).all()
    
    # We might have top5 from the latest detection, but typically we store them in DB or just omit.
    # To keep it completely robust, we pass an empty list if not available in current context.
    return render_template('result.html', detection=detection, organism=organism, chats=chats, top5=None)

@app.route('/api/chat/<int:detection_id>', methods=['POST'])
@login_required
def chat_api(detection_id):
    detection = DetectionHistory.query.get_or_404(detection_id)
    data = request.get_json()
    message = data.get('message', '')
    
    if not message:
        return jsonify({'error': 'Empty message'}), 400
        
    # Process through local RAG
    try:
        ai_response = get_rag_system().ask(message, context_animal=detection.organism_name)
    except Exception as e:
        print(f"Error in chat_api RAG retrieval: {e}")
        ai_response = f"I encountered an error accessing the local knowledge base: {str(e)}. Please make sure Ollama is running and all dependencies are fully installed."
    
    # Save to history
    chat = ChatHistory(user_id=current_user.id, detection_id=detection_id, message=message, response=ai_response)
    db.session.add(chat)
    db.session.commit()
    
    return jsonify({'response': ai_response})

@app.route('/toggle_favorite/<int:detection_id>', methods=['POST'])
@login_required
def toggle_favorite(detection_id):
    detection = DetectionHistory.query.get_or_404(detection_id)
    if detection.user_id == current_user.id:
        detection.is_favorite = not detection.is_favorite
        db.session.commit()
    return redirect(url_for('view_result', detection_id=detection_id))

@app.route('/download_pdf/<int:detection_id>')
@login_required
def download_pdf(detection_id):
    detection = DetectionHistory.query.get_or_404(detection_id)
    organism = OrganismCache.query.filter_by(name=detection.organism_name.lower()).first()
    
    output = PDFReportGenerator.generate_report(detection, organism, app.config)
    
    return send_file(
        output,
        as_attachment=True,
        download_name=f"{detection.organism_name.replace(' ', '_')}_report.pdf",
        mimetype='application/pdf'
    )

@app.route('/history')
@login_required
def history():
    detections = DetectionHistory.query.filter_by(user_id=current_user.id).order_by(DetectionHistory.detected_at.desc()).all()
    return render_template('history.html', history=detections)

@app.route('/history/delete/<int:detection_id>', methods=['POST'])
@login_required
def delete_detection(detection_id):
    detection = DetectionHistory.query.get_or_404(detection_id)
    if detection.user_id != current_user.id:
        flash('Unauthorized action.', 'error')
        return redirect(url_for('history'))
        
    # Delete associated chatbot chats for this detection
    ChatHistory.query.filter_by(detection_id=detection_id).delete()
    
    # Try to delete associated files on disk (image, processed image, heatmap)
    try:
        uploads_dir = app.config['UPLOAD_FOLDER']
        if detection.image_path:
            img_path = os.path.join(uploads_dir, detection.image_path)
            if os.path.exists(img_path): os.remove(img_path)
        if detection.processed_path:
            proc_path = os.path.join(uploads_dir, detection.processed_path)
            if os.path.exists(proc_path): os.remove(proc_path)
        if detection.heatmap_path:
            heat_path = os.path.join(uploads_dir, detection.heatmap_path)
            if os.path.exists(heat_path): os.remove(heat_path)
    except Exception as e:
        print(f"Error deleting physical files: {e}")

    db.session.delete(detection)
    db.session.commit()
    flash('Detection history entry deleted.', 'success')
    return redirect(url_for('history'))

@app.route('/history/clear', methods=['POST'])
@login_required
def clear_history():
    detections = DetectionHistory.query.filter_by(user_id=current_user.id).all()
    uploads_dir = app.config['UPLOAD_FOLDER']
    for d in detections:
        # Delete chatbot history
        ChatHistory.query.filter_by(detection_id=d.id).delete()
        
        # Delete files on disk
        try:
            if d.image_path:
                img_path = os.path.join(uploads_dir, d.image_path)
                if os.path.exists(img_path): os.remove(img_path)
            if d.processed_path:
                proc_path = os.path.join(uploads_dir, d.processed_path)
                if os.path.exists(proc_path): os.remove(proc_path)
            if d.heatmap_path:
                heat_path = os.path.join(uploads_dir, d.heatmap_path)
                if os.path.exists(heat_path): os.remove(heat_path)
        except Exception as e:
            print(f"Error clearing files: {e}")
            
        db.session.delete(d)
        
    db.session.commit()
    flash('All detection history cleared.', 'success')
    return redirect(url_for('history'))

@app.route('/analytics')
@login_required
def analytics():
    total_detections = DetectionHistory.query.filter_by(user_id=current_user.id).count()
    return render_template('analytics.html', total=total_detections)

@app.route('/admin')
@login_required
def admin():
    return render_template('admin.html')

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        username = request.form.get('username')
        if username:
            current_user.username = username
            db.session.commit()
            flash('Profile updated successfully!', 'success')
        else:
            flash('Username cannot be empty.', 'error')
        return redirect(url_for('profile'))
    return render_template('profile.html')

@app.route('/update_theme', methods=['POST'])
def update_theme():
    if current_user.is_authenticated:
        data = request.get_json()
        current_user.dark_mode = data.get('theme') == 'dark'
        db.session.commit()
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, port=5001, host='0.0.0.0')
