import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

def setup_nltk():
    for pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
        try:
            if 'punkt' in pkg:
                nltk.data.find(f'tokenizers/{pkg}')
            elif pkg in ('wordnet', 'omw-1.4'):
                nltk.data.find(f'corpora/{pkg}')
            else:
                nltk.data.find(f'corpora/{pkg}')
        except LookupError:
            nltk.download(pkg, quiet=True)

setup_nltk()

class TextCleaner:
    def __init__(
        self,
        language='english',
        remove_stopwords=True,        
        remove_punctuation=True,     
        remove_numbers=True,
        use_lemmatization=True,
        min_token_length=2,
    ):
        self.stop_words = set(stopwords.words(language))
        self.remove_stopwords = remove_stopwords
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.use_lemmatization = use_lemmatization
        self.min_token_length = min_token_length
        self._lemmatizer = WordNetLemmatizer() if use_lemmatization else None

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
            
        text = text.lower()
        
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))  
        
        if self.remove_numbers:
            text = re.sub(r'\d+', '', text)  
        
        tokens = word_tokenize(text)
        
        if self.remove_stopwords:
            tokens = [
                word for word in tokens 
                if word not in self.stop_words and word.strip() != ''
            ]  
        else:
            tokens = [word for word in tokens if word.strip() != '']

        # Filter short tokens
        if self.min_token_length > 1:
            tokens = [t for t in tokens if len(t) >= self.min_token_length]

        # Lemmatize
        if self._lemmatizer:
            tokens = [self._lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)
        
    def clean_corpus(self, corpus):
        return [self.clean_text(doc) for doc in corpus]

