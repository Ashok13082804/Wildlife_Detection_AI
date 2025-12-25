import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
import os

class WildlifeDetector:
    def __init__(self):
        # Load pre-trained MobileNetV2 on ImageNet
        self.model = MobileNetV2(weights='imagenet')

    def detect(self, img_path):
        img = image.load_img(img_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        preds = self.model.predict(x)
        # Get top 3 predictions
        results = decode_predictions(preds, top=3)[0]
        
        # We take the top result that fits our categories
        for imagenet_id, label, score in results:
            category = self._categorize(label)
            if category:
                return {
                    'label': label.replace('_', ' '),
                    'category': category,
                    'confidence': float(score)
                }
        
        # Fallback to the first result if no specific category matched
        top_result = results[0]
        return {
            'label': top_result[1].replace('_', ' '),
            'category': 'Unknown Living Organism',
            'confidence': float(top_result[2])
        }

    def _categorize(self, label):
        label = label.lower()
        
        # Define keywords for each category
        birds = ['bird', 'owl', 'eagle', 'hawk', 'sparrow', 'parrot', 'falcon', 'vulture', 'penguin', 'swan', 'duck', 'goose', 'peacock', 'ostrich', 'flamingo', 'woodpecker', 'kingfisher', 'robin', 'finch', 'canary', 'magpie', 'crow', 'raven', 'jay', 'starling', 'swallow', 'hummingbird', 'pigeon', 'dove', 'crane', 'stork', 'heron', 'pelican', 'albatross', 'gull', 'tern', 'puffin', 'auk', 'kiwi', 'emu', 'cassowary', 'rheas', 'moa', 'chicken', 'rooster', 'hen', 'turkey', 'quail', 'pheasant', 'grouse', 'partridge', 'peafowl', 'guineafowl']
        
        insects = ['insect', 'ant', 'bee', 'wasp', 'butterfly', 'moth', 'beetle', 'cockroach', 'cricket', 'grasshopper', 'dragonfly', 'fly', 'mosquito', 'gnat', 'termite', 'flea', 'louse', 'mantis', 'cicada', 'aphid', 'scale', 'thrip', 'earwig', 'silverfish', 'firebrat', 'springtail', 'mayfly', 'stonefly', 'alderfly', 'dobsonfly', 'lacewing', 'antlion', 'mantidfly', 'scorpionfly', 'hangingfly', 'caddisfly', 'scorpion', 'spider', 'tick', 'mite', 'centipede', 'millipede']
        
        animals = ['dog', 'cat', 'elephant', 'tiger', 'lion', 'bear', 'wolf', 'fox', 'deer', 'horse', 'cow', 'pig', 'sheep', 'goat', 'monkey', 'ape', 'giraffe', 'zebra', 'hippo', 'rhino', 'kangaroo', 'koala', 'panda', 'leopard', 'cheetah', 'jaguar', 'cougar', 'lynx', 'panther', 'hyena', 'jackal', 'coyote', 'raccoon', 'badger', 'otter', 'seal', 'walrus', 'whale', 'dolphin', 'porpoise', 'manatee', 'dugong', 'bat', 'rabbit', 'hare', 'squirrel', 'chipmunk', 'beaver', 'mouse', 'rat', 'hamster', 'guinea_pig', 'gerbil', 'hedgehog', 'mole', 'shrew', 'platypus', 'echidna', 'armadillo', 'sloth', 'anteater', 'pangolin', 'aardvark', 'lemur', 'tarsier', 'marmoset', 'macaque', 'baboon', 'gibbon', 'orangutan', 'gorilla', 'chimpanzee', 'bonobo', 'human']
        
        # More generic check
        if any(b in label for b in birds): return 'Bird'
        if any(i in label for i in insects): return 'Insect'
        if any(a in label for a in animals): return 'Animal'
        
        # If no match, check if it's a mammal (usually dogs/cats have specific names)
        # We can add more specific ImageNet IDs later if needed
        return 'Animal' # Most other things in ImageNet are animals
