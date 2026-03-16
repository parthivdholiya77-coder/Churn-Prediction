from sklearn.preprocessing import FunctionTransformer
import pandas as pd
def feature_engineering(df):
    df = df.copy()
    df['gender'] = df['gender'].map({'Male':0, 'Female':1})

    binary_cols = ['SeniorCitizen','Partner','Dependents','PhoneService','PaperlessBilling']
    for col in binary_cols:
        df[col] = df[col].map({'Yes':1,'No':0})

    service_cols = ['MultipleLines','OnlineSecurity','OnlineBackup',
                    'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    for col in service_cols:
        df[col] = df[col].map({
            'Yes':1,
            'No':0,
            'No phone service':0,
            'No internet service':0
        })

    df['Contract'] = df['Contract'].map({
        'Month-to-month':0,
        'One year':1,
        'Two year':2
    })
    df['avg_monthly_spend'] = df['TotalCharges'] / (df['tenure'] + 1)

    df['tenure_group'] = pd.cut(
        df['tenure'],
        bins=[-1,12,24,36,48,60,72],
        labels=[1,2,3,4,5,6]
    ).astype(int)
    return df

feature_transformer = FunctionTransformer(feature_engineering)
