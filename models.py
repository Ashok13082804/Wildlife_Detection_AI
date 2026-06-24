from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    username = db.Column(db.String(100), unique=True, nullable=True)
    password = db.Column(db.String(200), nullable=False)
    avatar = db.Column(db.String(200), default='avatar1.png')
    dark_mode = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class DetectionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    organism_name = db.Column(db.String(100), nullable=False)
    scientific_name = db.Column(db.String(150), nullable=True)
    category = db.Column(db.String(50), nullable=False) # Animal, Bird, Insect
    confidence = db.Column(db.Float, default=0.0)
    image_path = db.Column(db.String(200), nullable=True) # Original uploaded image
    processed_path = db.Column(db.String(200), nullable=True) # Labeled image with bounding boxes
    heatmap_path = db.Column(db.String(200), nullable=True) # Grad-CAM activation map
    is_favorite = db.Column(db.Boolean, default=False)
    detected_at = db.Column(db.DateTime, default=datetime.utcnow)

class OrganismCache(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False) # lowercase search key
    common_name = db.Column(db.String(100), nullable=True)
    scientific_name = db.Column(db.String(150))
    category = db.Column(db.String(50))
    
    # Taxonomy
    kingdom = db.Column(db.String(100), default='Animalia')
    phylum = db.Column(db.String(100), default='Chordata')
    class_name = db.Column(db.String(100), default='Mammalia')
    order = db.Column(db.String(100), default='Carnivora')
    family = db.Column(db.String(100), default='Felidae')
    genus = db.Column(db.String(100), default='Panthera')
    species = db.Column(db.String(100), default='P. tigris')
    
    # Characteristics
    habitat = db.Column(db.Text)
    characteristics = db.Column(db.Text)
    lifespan = db.Column(db.String(100))
    behavior = db.Column(db.Text)
    food_habits = db.Column(db.Text)
    distribution = db.Column(db.Text)
    diet_type = db.Column(db.String(50)) # Herbivore, Carnivore, Omnivore, etc.
    ecological_role = db.Column(db.Text)
    benefits = db.Column(db.Text)
    harmful_effects = db.Column(db.Text)
    
    # Conservation Information
    iucn_status = db.Column(db.String(100), default='Least Concern') # e.g., Critically Endangered, Vulnerable, Endangered
    population_trend = db.Column(db.String(100), default='Stable')
    threats = db.Column(db.Text)
    predators = db.Column(db.Text, default='Humans')
    
    # Fun Facts & Related Data
    fun_facts = db.Column(db.Text)
    similar_species = db.Column(db.Text) # pipe separated, e.g., "Lion|Jaguar|Leopard"

class ChatHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    detection_id = db.Column(db.Integer, db.ForeignKey('detection_history.id'), nullable=False)
    message = db.Column(db.Text, nullable=False)
    response = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
