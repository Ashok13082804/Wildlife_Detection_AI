import wikipediaapi
import re

class OrganismInfoService:
    def __init__(self):
        self.wiki = wikipediaapi.Wikipedia(
            user_agent='WildlifeDetectionSystem/1.0',
            language='en',
            extract_format=wikipediaapi.ExtractFormat.WIKI
        )

    def get_info(self, organism_name):
        page = self.wiki.page(organism_name)
        if not page.exists():
            # Try a second attempt with capitalized name or slight variation if needed
            page = self.wiki.page(organism_name.capitalize())
            if not page.exists():
                return None

        # Basic Info
        data = {
            'common_name': page.title,
            'scientific_name': self._extract_scientific_name(page.summary) or "N/A",
            'summary': page.summary[:500] + "...",
            'habitat': self._get_section_text(page, ['Habitat', 'Distribution', 'Ecology']),
            'physical_characteristics': self._get_section_text(page, ['Description', 'Appearance', 'Physical characteristics']),
            'lifespan': self._get_section_text(page, ['Lifespan', 'Life cycle', 'Reproduction']),
            'behavior': self._get_section_text(page, ['Behavior', 'Lifestyle']),
            'food_habits': self._get_section_text(page, ['Diet', 'Feeding', 'Food habits']),
            'distribution': self._get_section_text(page, ['Distribution', 'Geographic range', 'Range', 'Countries', 'Location']),
            'ecological_role': self._get_section_text(page, ['Ecological role', 'Ecosystem', 'Ecology']),
            'benefits': self._get_section_text(page, ['Importance', 'Relationship with humans', 'Cultural significance', 'Economical value']),
            'harmful_effects': self._get_section_text(page, ['Threats', 'Conservation', 'Status', 'Human impact']),
            'similar_species': self._get_related_items(page),
            'diet_type': self._determine_diet_type(page.text)
        }
        
        # Clean data - if empty, provide a default
        for key in data:
            if not data[key] or data[key] == "N/A" or (isinstance(data[key], list) and not data[key]):
                if key == 'similar_species':
                    data[key] = [f"Related {organism_name} species", "Regional fauna", "Ecosystem partners"]
                else:
                    data[key] = f"Information about {key} for {organism_name} is currently being researched."

        return data

    def _get_related_items(self, page):
        related = []
        for section in page.sections:
            if 'see also' in section.title.lower():
                # Extract first few lines as related names
                lines = section.text.split('\n')
                for line in lines:
                    cleaned = line.strip('* ')
                    if cleaned and len(cleaned) < 50:
                        related.append(cleaned)
                    if len(related) >= 4: break
                break
        return related

    def _get_section_text(self, page, section_names):
        for section in page.sections:
            if any(name.lower() in section.title.lower() for name in section_names):
                return section.text[:1000] # Limit length
            # Check sub-sections
            for sub in section.sections:
                if any(name.lower() in sub.title.lower() for name in section_names):
                    return sub.text[:1000]
        return "N/A"

    def _extract_scientific_name(self, summary):
        # Look for italicized text or patterns like (Genus species)
        match = re.search(r'\(([^)]+)\)', summary)
        if match:
            # Often scientific name is in parentheses after the common name
            parts = match.group(1).split()
            if len(parts) >= 2:
                return " ".join(parts[:2])
        return None

    def _determine_diet_type(self, text):
        text = text.lower()
        if 'herbivore' in text or 'eats plants' in text or 'vegetation' in text:
            return 'Herbivore'
        if 'carnivore' in text or 'eats meat' in text or 'predator' in text:
            return 'Carnivore'
        if 'omnivore' in text or 'eats both' in text:
            return 'Omnivore'
        if 'scavenger' in text:
            return 'Scavenger'
        return 'Unknown'
