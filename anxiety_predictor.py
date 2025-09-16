import joblib
import numpy as np

# Load saved model and preprocessors
model = joblib.load('anxiety_model.joblib')
scaler = joblib.load('scaler.joblib')
label_encoder = joblib.load('label_encoder.joblib')

def get_user_input():
    print("Enter your behavioral data between 11 PM and 3 AM:")
    
    # Prompt user for each feature (in order)
    age = float(input("Age (20-30): "))
    repetitive_app_checks = float(input("Repetitive App Checks (count): "))
    typing_hesitation = float(input("Typing Hesitation (seconds): "))
    long_idle_periods = float(input("Long Idle Periods (count): "))
    entertainment_usage = float(input("Entertainment Usage (hours): "))
    notifications_ignored = float(input("Number of Ignored Notifications: "))
    usage_spike = float(input("Usage Spike (times): "))
    job_app_usage = float(input("Job Application Usage Time (minutes): "))
    job_application_attempts = float(input("Job Application Attempts (count): "))
    resume_opens = float(input("Resume Opens (count): "))
    job_notifications_checked = float(input("Job Notifications Checked (count): "))
    message_response_delay = float(input("Message Response Delay (seconds): "))
    social_media_time_increase = float(input("Social Media Time Increase (%): "))
    sleep_interruptions = float(input("Sleep Interruptions (count): "))
    
    features = [age, repetitive_app_checks, typing_hesitation, long_idle_periods,
                entertainment_usage, notifications_ignored, usage_spike,
                job_app_usage, job_application_attempts, resume_opens,
                job_notifications_checked, message_response_delay,
                social_media_time_increase, sleep_interruptions]
    
    return np.array([features])

def main():
    user_data = get_user_input()
    
    # Scale features
    user_data_scaled = scaler.transform(user_data)
    
    # Predict
    pred_encoded = model.predict(user_data_scaled)
    pred_label = label_encoder.inverse_transform(pred_encoded)
    
    print(f"\nPredicted Anxiety Level: {pred_label[0]}")

if __name__ == "__main__":
    main()
