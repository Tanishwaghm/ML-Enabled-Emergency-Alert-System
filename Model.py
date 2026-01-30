import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, recall_score, make_scorer
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from joblib import dump, load  # Add this with your other imports

warnings.filterwarnings("ignore")

# Configuration
AUDIO_DIR = 'audio_dataset'
CLASSES = ['help', 'no_help']
MIN_DURATION = 0.5  # seconds
SAMPLE_RATE = 22050
TEST_SIZE = 0.2
RANDOM_STATE = 42

def extract_vocal_features(audio, sr):
    features = []
    
    # 1. Amplitude features (3)
    features.extend([np.mean(audio), np.std(audio), np.median(np.abs(audio))])
    
    # 2. Spectral features (10)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=10)
    features.extend(np.mean(mfccs, axis=1))
    
    # 3. Pitch features (2)
    pitches = librosa.yin(audio, fmin=50, fmax=2000, sr=sr)
    pitches = pitches[~np.isnan(pitches)]
    features.extend([np.mean(pitches) if len(pitches) > 0 else 0,
                   np.std(pitches) if len(pitches) > 0 else 0])
    
    # 4. Voice quality (1)
    spectral_flatness = librosa.feature.spectral_flatness(y=audio)
    features.append(np.mean(spectral_flatness))
    
    return np.array(features)  # Total: 3 + 10 + 2 + 1 = 16 features

def load_dataset():
    """Load and validate audio files"""
    X, y = [], []
    
    for label, class_name in enumerate(CLASSES):
        class_dir = os.path.join(AUDIO_DIR, class_name)
        if not os.path.exists(class_dir):
            continue
            
        for file in os.listdir(class_dir):
            if file.endswith('.wav'):
                file_path = os.path.join(class_dir, file)
                try:
                    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=2.0)
                    if len(audio)/sr >= MIN_DURATION:
                        audio = librosa.util.normalize(audio)
                        feat = extract_vocal_features(audio, sr)
                        if feat is not None:
                            X.append(feat)
                            y.append(label)
                except Exception as e:
                    continue
    
    return np.array(X), np.array(y)

def evaluate_model(model, X, y, name):
    """Enhanced evaluation focusing on recall"""
    # Custom scorer prioritizing recall for help class (label=1)
    scorers = {
        'accuracy': make_scorer(accuracy_score),
        'recall': make_scorer(recall_score, pos_label=1)
    }
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_accuracy = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    cv_recall = cross_val_score(model, X, y, cv=cv, scoring='recall')
    
    # Final evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Results
    print(f"\n{name} Performance:")
    print(f"CV Accuracy: {np.mean(cv_accuracy):.2f} (±{np.std(cv_accuracy):.2f})")
    print(f"CV Recall (Help): {np.mean(cv_recall):.2f} (±{np.std(cv_recall):.2f})")
    print("\nTest Set Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['Non-Help', 'Help'],
               yticklabels=['Non-Help', 'Help'])
    plt.title(f'{name} Performance\nAccuracy: {np.mean(cv_accuracy):.2f}, Recall: {np.mean(cv_recall):.2f}')
    plt.show()
    
    return np.mean(cv_accuracy), np.mean(cv_recall), model

def main():
    print("\n=== Optimized Vocal Help Detection ===")
    
    # Load data
    X, y = load_dataset()
    print(f"\nLoaded {len(X)} samples ({np.bincount(y)[0]} non-help, {np.bincount(y)[1]} help)")
    
    if len(X) < 20:
        print("\nWarning: Small dataset - consider collecting more samples")
        print("Recommended minimum: 20 per class")
    
    # Initialize models optimized for recall
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            class_weight='balanced',
            random_state=RANDOM_STATE
        ),
        "SVM (Linear)": SVC(
            kernel='linear',
            C=1,
            class_weight='balanced',
            probability=True,
            random_state=RANDOM_STATE
        )
    }
    
    # Evaluate models
    results = {}
    for name, model in models.items():
        accuracy, recall, trained_model = evaluate_model(model, X, y, name)
        results[name] = (accuracy, recall, trained_model)
    
    # Select best model based on recall then accuracy
    best_name = max(results, key=lambda x: (results[x][1], results[x][0]))
    best_accuracy, best_recall, best_model = results[best_name]
    
    print(f"\nFinal Recommendation: {best_name}")
    print(f"- CV Accuracy: {best_accuracy:.2f}")
    print(f"- CV Recall (Help): {best_recall:.2f}")
    
    # Train final model on all data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    final_model = best_model.fit(X_scaled, y)
    
    print("\nTo deploy:")
    print("1. Save model:")
    print("   from joblib import dump")
    print("   dump(final_model, 'help_detector.joblib')")
    print("2. For predictions:")
    print("   features = extract_vocal_features(audio, 22050)")
    print("   prediction = final_model.predict([features])")
# Save to a single file
    # Wrong: You're saving 'model' instead of 'final_model'
    dump({
    'model': final_model,  # This should be final_model
    'scaler': scaler,
    'sample_rate': SAMPLE_RATE
}, 'help_detector.joblib')


if __name__ == "__main__":
    main()
