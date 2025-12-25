from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class DetectionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    organism_name = db.Column(db.String(100), nullable=False)
    category = db.Column(db.String(50), nullable=False) # Animal, Bird, Insect
    image_path = db.Column(db.String(200), nullable=True)
    detected_at = db.Column(db.DateTime, default=datetime.utcnow)

class OrganismCache(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False)
    scientific_name = db.Column(db.String(150))
    category = db.Column(db.String(50))
    habitat = db.Column(db.Text)
    characteristics = db.Column(db.Text)
    lifespan = db.Column(db.String(100))
    behavior = db.Column(db.Text)
    food_habits = db.Column(db.Text)
    distribution = db.Column(db.Text)
    diet_type = db.Column(db.String(50)) # Herbivore, etc.
    ecological_role = db.Column(db.Text)
    benefits = db.Column(db.Text)
    harmful_effects = db.Column(db.Text)
    similar_species = db.Column(db.Text) # To store suggested similar organisms
