import io
import os
from fpdf import FPDF

class PDFReportGenerator:
    @staticmethod
    def clean_text(text):
        if not text:
            return ""
        # Handle unicode/special characters
        return str(text).replace('\u2013', '-').replace('\u2014', '-').replace('\u2018', "'").replace('\u2019', "'")

    @staticmethod
    def generate_report(detection, organism, app_config):
        pdf = FPDF()
        pdf.add_page()
        
        # Title
        pdf.set_font("Helvetica", 'B', 24)
        pdf.set_text_color(46, 204, 113) # Primary color
        title = "Wildlife Detection Report"
        pdf.cell(0, 20, PDFReportGenerator.clean_text(title), new_x="LMARGIN", new_y="NEXT", align='C')
        
        # Detected Animal
        pdf.set_font("Helvetica", 'B', 18)
        pdf.set_text_color(52, 152, 219)
        name = organism.common_name if organism.common_name else detection.organism_name
        pdf.cell(0, 10, PDFReportGenerator.clean_text(name.upper()), new_x="LMARGIN", new_y="NEXT", align='C')
        
        # Confidence
        pdf.set_font("Helvetica", 'I', 12)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 10, f"AI Confidence Score: {detection.confidence * 100:.1f}%", new_x="LMARGIN", new_y="NEXT", align='C')
        
        pdf.ln(10)
        
        # Embed images if they exist
        uploads_dir = app_config['UPLOAD_FOLDER']
        
        img_w = 80
        img_h = 80
        
        processed_img_path = os.path.join(uploads_dir, detection.processed_path) if detection.processed_path else None
        heatmap_img_path = os.path.join(uploads_dir, detection.heatmap_path) if detection.heatmap_path else None
        
        y_img = pdf.get_y()
        images_embedded = False
        if processed_img_path and os.path.exists(processed_img_path):
            pdf.image(processed_img_path, x=20, y=y_img, w=img_w)
            images_embedded = True
        if heatmap_img_path and os.path.exists(heatmap_img_path):
            pdf.image(heatmap_img_path, x=110, y=y_img, w=img_w)
            images_embedded = True
            
        if images_embedded:
            pdf.set_y(y_img + img_h + 10)
        else:
            pdf.ln(5)
        
        # Taxonomy Section
        pdf.set_font("Helvetica", 'B', 14)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 10, "Taxonomy", new_x="LMARGIN", new_y="NEXT")
        
        pdf.set_font("Helvetica", '', 11)
        taxonomy_info = (
            f"Kingdom: {organism.kingdom}\n"
            f"Phylum: {organism.phylum}\n"
            f"Class: {organism.class_name}\n"
            f"Order: {organism.order}\n"
            f"Family: {organism.family}\n"
            f"Genus: {organism.genus}\n"
            f"Species: {organism.species}"
        )
        pdf.multi_cell(0, 6, PDFReportGenerator.clean_text(taxonomy_info))
        pdf.ln(5)
        
        # Biological Characteristics
        sections = [
            ("Habitat", organism.habitat),
            ("Diet & Food Habits", f"{organism.diet_type} - {organism.food_habits}" if organism.food_habits else organism.diet_type),
            ("Lifespan", organism.lifespan),
            ("Behavior", organism.behavior),
            ("Conservation Status (IUCN)", organism.iucn_status),
            ("Population Trend", organism.population_trend),
            ("Threats", organism.threats),
            ("Fun Facts", organism.fun_facts)
        ]
        
        for section_title, content in sections:
            if content and str(content).strip() and str(content) != "None":
                pdf.set_font("Helvetica", 'B', 12)
                pdf.set_text_color(52, 152, 219)
                pdf.cell(0, 10, section_title, new_x="LMARGIN", new_y="NEXT")
                
                pdf.set_font("Helvetica", '', 11)
                pdf.set_text_color(0, 0, 0)
                pdf.multi_cell(0, 6, PDFReportGenerator.clean_text(content))
                pdf.ln(5)
                
        # Output to a bytes buffer
        output = io.BytesIO()
        pdf.output(output)
        output.seek(0)
        return output
