import pandas as pd
import numpy as np

np.random.seed(42)

def generate_data_unemployment(num_samples=500):
    data = []

    for _ in range(num_samples):
        age = np.random.randint(20, 31)

        # Behavioral features
        repetitive_app_checks = np.random.poisson(5)
        typing_hesitation = np.random.uniform(0.1, 3.0)  # seconds hesitation
        long_idle_periods = np.random.poisson(2)
        entertainment_usage = np.random.uniform(0, 4)  # hours
        notifications_ignored = np.random.poisson(3)
        usage_spike = np.random.choice([0, 1], p=[0.7, 0.3])

        # Unemployment anxiety-related features
        job_app_usage_time = np.random.uniform(0, 120)  # minutes
        job_application_attempts = np.random.poisson(2)
        resume_opens = np.random.poisson(1)
        job_notifications_checked = np.random.poisson(4)
        message_response_delay = np.random.uniform(0, 300)  # seconds
        social_media_increase = np.random.uniform(-10, 50)  # percent increase
        sleep_interruptions = np.random.poisson(3)

        # Calculate anxiety score with weights (adjust as needed)
        anxiety_score = 0
        if repetitive_app_checks > 7:
            anxiety_score += 2
        if typing_hesitation > 1.5:
            anxiety_score += 2
        elif typing_hesitation > 0.8:
            anxiety_score += 1
        if long_idle_periods > 3:
            anxiety_score += 2
        elif long_idle_periods > 1:
            anxiety_score += 1
        if entertainment_usage > 3:
            anxiety_score += 2
        elif entertainment_usage > 1.5:
            anxiety_score += 1
        if notifications_ignored > 4:
            anxiety_score += 1
        if usage_spike == 1:
            anxiety_score += 2

        # Unemployment-related weights
        if job_app_usage_time > 60:
            anxiety_score += 2
        elif job_app_usage_time > 30:
            anxiety_score += 1
        if job_application_attempts > 3:
            anxiety_score += 2
        elif job_application_attempts > 1:
            anxiety_score += 1
        if resume_opens > 2:
            anxiety_score += 1
        if job_notifications_checked > 5:
            anxiety_score += 2
        if message_response_delay > 180:
            anxiety_score += 1
        if social_media_increase > 20:
            anxiety_score += 1
        if sleep_interruptions > 4:
            anxiety_score += 2

        anxiety_score = min(anxiety_score, 10)  # max score = 10

        # Anxiety level label
        if anxiety_score <= 3:
            anxiety_level = 'Low'
        elif anxiety_score <= 6:
            anxiety_level = 'Medium'
        else:
            anxiety_level = 'High'

        data.append([
            age,
            repetitive_app_checks,
            typing_hesitation,
            long_idle_periods,
            entertainment_usage,
            notifications_ignored,
            usage_spike,
            job_app_usage_time,
            job_application_attempts,
            resume_opens,
            job_notifications_checked,
            message_response_delay,
            social_media_increase,
            sleep_interruptions,
            anxiety_score,
            anxiety_level
        ])

    columns = [
        'Age',
        'Repetitive_App_Checks',
        'Typing_Hesitation_Seconds',
        'Long_Idle_Periods',
        'Entertainment_Usage_Hours',
        'Notifications_Ignored',
        'Usage_Spike',
        'Job_App_Usage_Time_Minutes',
        'Job_Application_Attempts',
        'Resume_Opens',
        'Job_Notifications_Checked',
        'Message_Response_Delay_Seconds',
        'Social_Media_Time_Increase_Percent',
        'Sleep_Interruptions',
        'Anxiety_Score',
        'Anxiety_Level'
    ]

    df = pd.DataFrame(data, columns=columns)
    return df

if __name__ == "__main__":
    df = generate_data_unemployment(500)
    df.to_csv('anxiety_data_unemployment.csv', index=False)
    print("Dataset created and saved as 'anxiety_data_unemployment.csv'")
    print(df.head())
