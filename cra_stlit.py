import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd
from sqlalchemy import create_engine


st.title("Credit Risk Analytics Dashboard")
st.header("My First Streamlit Application")
st.success("streamlit is working successfully!")
st.divider()

st.write("The Data Frame of Credit_Risk_Analysis")
import pandas as pd
df = pd.read_csv(r'C:\Users\dell\Documents\first_project\CRA_CLEANED_EDA_DATA.csv')
st.dataframe(df)


Num_Disct = ['HOUR_APPR_PROCESS_START','NFLAG_LAST_APPL_IN_DAY']
Num_Cont = ['AMT_ANNUITY', 'AMT_APPLICATION', 'AMT_CREDIT','AMT_GOODS_PRICE','DAYS_DECISION', 'SELLERPLACE_AREA', 'CNT_PAYMENT']
Cat_clmn = df.select_dtypes(include='str').columns

st.write("**Distibution of Numerical Discreate columns using Countplot and Piechart:**")

#countplot + pie chart for every numeric discreat column
for clm in Num_Disct:
    fig, ax = plt.subplots(1, 2, figsize=(10, 6))
    sns.countplot(data=df, x=clm, ax=ax[0])
    ax[0].set_xlabel(clm)
    ax[0].set_ylabel('Count')
    ax[0].set_title(f'Count of {clm}')
    labels = df[clm].value_counts().index
    values = df[clm].value_counts().values
    ax[1].pie(values,labels=labels,autopct='%1.1f%%',startangle=90)
    ax[1].set_title(f"{clm}Distribution")
    st.pyplot(fig)
    plt.close(fig)
   
st.write('## Countplot and Piechart')
st.write("**Distibution of catogorical columns**")
# countplot + pie for every categorical column
for clm in Cat_clmn:
        fig,ax = plt.subplots(1, 2, figsize=(10, 6))
        sns.countplot(data=df, x=clm, ax=ax[0])
        ax[0].set_xlabel(clm)
        ax[0].set_ylabel('Count')
        ax[0].set_title(f'Count of {clm}')
        ax[0].tick_params(axis="x",rotation=45)

        values = df[clm].value_counts()
        ax[1].pie(values.values,labels=values.index,autopct='%1.1f%%')
        ax[1].set_title(f'{clm} Distribution')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


st.write("**Distibution of Numerical continious columns using Histogram and Boxplot:**")
# histogram + boxplot pair for every continuous column
for clm in Num_Cont:
    fig,ax = plt.subplots(1, 2, figsize=(12,5))
    sns.histplot(data=df, x=clm, bins=20, kde=True , color="#6f63f0",ax=ax[0])
    ax[0].set_xlabel(clm)
    ax[0].set_ylabel('Frequency')
    ax[0].set_title(f'Distribution of {clm}')
    
    sns.boxplot(y=clm, data=df, color="#a75d20", ax=ax[1])
    ax[1].set_ylabel(clm)
    ax[1].set_title(f'Boxplot of {clm}')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.divider()

st.write("**Bivariate Analysis**")

Feat_num_cont_clmn = ['AMT_ANNUITY','AMT_APPLICATION','AMT_CREDIT','AMT_GOODS_PRICE','DAYS_DECISION','CNT_PAYMENT']
Feat_num_disc_clmn = ['HOUR_APPR_PROCESS_START','NFLAG_LAST_APPL_IN_DAY']
Feat_catg_clmn = ['NAME_CONTRACT_TYPE','WEEKDAY_APPR_PROCESS_START','FLAG_LAST_APPL_PER_CONTRACT','NAME_CASH_LOAN_PURPOSE','NAME_PAYMENT_TYPE','NAME_CLIENT_TYPE','NAME_PRODUCT_TYPE','NAME_PORTFOLIO','CHANNEL_TYPE','NAME_YIELD_GROUP','NAME_SELLER_INDUSTRY']
Target_1_NC_Status = 'NAME_CONTRACT_STATUS'
Target_2_DL_due_above_90D = 'DL_due_above_90D'

st.write("## Target_1_Loan_Repayment")

# Loop: bar plot (mean) + box plot (spread) of contract status for each numerical continious clmn feature
# xticks rotation keeps long category names readable

for clm in Feat_num_cont_clmn:
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    sns.barplot(data=df, x=Target_1_NC_Status, y=clm )
    plt.xlabel('Target_1_NC_Status')
    plt.ylabel(clm)
    plt.xticks(rotation=90)
    plt.title(f'Bar Plot of {Target_1_NC_Status} vs {clm}')

    plt.subplot(1, 2, 2)
    sns.boxplot(data=df,x=Target_1_NC_Status,y=clm)
    plt.xlabel('Target_1_NC_Status')
    plt.ylabel(clm)
    plt.title(f'Box Plot of {Target_1_NC_Status} vs {clm}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(plt.gcf())
    plt.close()



st.write("## Bar Chart of Contract Status for Categorical Columns")

# Loop: Bar chart of contract status for each categorical column

for clm in Feat_catg_clmn:
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df,x='NAME_CONTRACT_STATUS',y=clm)
    plt.title(f'Count Plot of NAME_CONTRACT_STATUS vs {clm}')
    plt.xlabel('NAME_CONTRACT_STATUS')
    plt.ylabel(clm)
    plt.xticks(rotation=90, ha='center')
    plt.tight_layout()
    st.pyplot(plt.gcf())
    plt.close()


st.write("## Target_2_Loan_Default_Prediction")
st.write("**Scatter Plot and Regression Plot**")

# Loop: Scatter + Regression plot of every continuous feature
# vs Days last due above 90 days

for col in Feat_num_cont_clmn:

    plt.figure(figsize=(10, 6))

    # Scatter Plot
    plt.subplot(1, 2, 1)

    sns.scatterplot(
        data=df,
        x=col,
        y='DL_due_above_90D'
    )

    plt.title(f'Scatter Plot of DL_due_above_90D vs {col}')

    # Regression Plot
    plt.subplot(1, 2, 2)

    sns.regplot(
        data=df,
        x=col,
        y='DL_due_above_90D'
    )

    plt.title(f'Regression Plot of DL_due_above_90D vs {col}')

    plt.tight_layout()
    st.pyplot(plt.gcf())
    plt.close()

st.divider()

#python connect with Sql
username = 'root'
password = '1234'
host = 'localhost'
database = 'cra_project'
engine = create_engine(f'mysql+pymysql://{username}:{password}@{host}/{database}')



st.write("## Customer Finaancial Insights")
st.write("Q1. Retrieve all records from the table.")

df_q1 = pd.read_sql("""SELECT * 
FROM cra_cleaned_data""", con=engine)
st.dataframe(df_q1)

st.write("Q2. Display all loan applications with their contract type and contract status.")
df_q2 = pd.read_sql("""SELECT SK_ID_CURR, NAME_CONTRACT_TYPE, NAME_CONTRACT_STATUS 
FROM cra_cleaned_data""", con=engine)
st.dataframe(df_q2)

st.write("Q3. Retrieve all applications where the contract status is 'Approved'.")
df_q3 = pd.read_sql("""SELECT * 
FROM cra_cleaned_data 
WHERE NAME_CONTRACT_STATUS = 'Approved'""", con=engine)
st.dataframe(df_q3)

st.write("#Q4.Display all applications where the contract status is 'Refused'.")
df_q4 = pd.read_sql("""SELECT * 
FROM cra_cleaned_data 
WHERE NAME_CONTRACT_STATUS = 'Refused'""", con=engine)
st.dataframe(df_q4)

st.write("#Q5. Retrieve all applications belonging to the 'Repeater' client type.")
df_q5 = pd.read_sql("""SELECT * 
FROM cra_cleaned_data 
WHERE NAME_CLIENT_TYPE = 'Repeater'""", con=engine)
st.dataframe(df_q5)

st.write("#Q6. Calculate the total number of loan applications.")
df_q6 = pd.read_sql("""SELECT COUNT(*) AS total_applications 
FROM cra_cleaned_data""", con=engine)
st.dataframe(df_q6)

st.write("#Q7. Calculate the total credit amount across all applications.")
df_q7 = pd.read_sql("""SELECT SUM(AMT_CREDIT) AS total_credit_amount 
FROM cra_cleaned_data""", con=engine)
st.dataframe(df_q7)

st.write("#Q8. Calculate the average loan application amount.")
df_q8 = pd.read_sql("""SELECT AVG(AMT_APPLICATION) AS avg_application_amount 
FROM cra_cleaned_data""", con=engine)
st.dataframe(df_q8)

st.write("#Q9. Count the number of applications for each contract status.")
df_q9 = pd.read_sql("""SELECT NAME_CONTRACT_STATUS, COUNT(*) AS application_count 
FROM cra_cleaned_data 
GROUP BY NAME_CONTRACT_STATUS""", con=engine)
st.dataframe(df_q9)

st.write("#Q10. Calculate the average annuity amount for each contract type.")
df_q10 = pd.read_sql("""SELECT NAME_CONTRACT_TYPE, AVG(AMT_ANNUITY) AS avg_annuity 
FROM cra_cleaned_data 
GROUP BY NAME_CONTRACT_TYPE""", con=engine)
st.dataframe(df_q10)

st.write("#Q11. Retrieve loan applications where the credit amount is greater than 500,000.")
df_q11 = pd.read_sql("""SELECT * 
FROM cra_cleaned_data 
WHERE AMT_CREDIT > 500000""", con=engine)
st.dataframe(df_q11)

st.write("#Q12. Find applications where the down payment amount is greater than 50,000.")
df_q12 = pd.read_sql("""SELECT *, (AMT_GOODS_PRICE - AMT_APPLICATION) AS down_payment 
FROM cra_cleaned_data 
WHERE (AMT_GOODS_PRICE - AMT_APPLICATION) > 50000""", con=engine)
st.dataframe(df_q12)

st.write("#Q13. Count the number of applications for each client type.")
df_q13 = pd.read_sql("""SELECT NAME_CLIENT_TYPE, COUNT(*) AS application_count 
FROM cra_cleaned_data 
GROUP BY NAME_CLIENT_TYPE""", con=engine)
st.dataframe(df_q13)

st.write("#Q14. Calculate the average credit amount for each loan contract status")
df_q14 = pd.read_sql("""SELECT NAME_CONTRACT_STATUS, AVG(AMT_CREDIT) AS avg_credit_amount 
FROM cra_cleaned_data 
GROUP BY NAME_CONTRACT_STATUS""", con=engine)
st.dataframe(df_q14)

st.write("#Q15. Find the top 5 product combinations with the highest number of applications.")
df_q15 = pd.read_sql("""SELECT PRODUCT_COMBINATION, COUNT(*) AS application_count 
FROM cra_cleaned_data 
GROUP BY PRODUCT_COMBINATION 
ORDER BY application_count DESC 
LIMIT 5""", con=engine)
st.dataframe(df_q15)

st.write("#Q16. Calculate the total credit amount for approved and refused applications separately.")
df_q16 = pd.read_sql("""SELECT NAME_CONTRACT_STATUS, SUM(AMT_CREDIT) AS total_credit_amount 
FROM cra_cleaned_data 
WHERE NAME_CONTRACT_STATUS IN ('Approved', 'Refused') 
GROUP BY NAME_CONTRACT_STATUS""", con=engine)
st.dataframe(df_q16)

st.write("#Q17. Find the top 3 contract types with the highest average credit amount")
df_q17 = pd.read_sql("""SELECT NAME_CONTRACT_TYPE, AVG(AMT_CREDIT) AS avg_credit_amount 
FROM cra_cleaned_data 
GROUP BY NAME_CONTRACT_TYPE 
ORDER BY avg_credit_amount DESC 
LIMIT 3""", con=engine)
st.dataframe(df_q17)

st.write("#Q18. Calculate the total application amount for each payment type.")
df_q18 = pd.read_sql("""SELECT NAME_PAYMENT_TYPE, SUM(AMT_APPLICATION) AS total_application_amount 
FROM cra_cleaned_data 
GROUP BY NAME_PAYMENT_TYPE""", con=engine)
st.dataframe(df_q18)

st.write("#Q19. Identify the top 5 seller industries based on total credit amount.")
df_q19 = pd.read_sql("""SELECT NAME_SELLER_INDUSTRY, SUM(AMT_CREDIT) AS total_credit_amount 
FROM cra_cleaned_data 
GROUP BY NAME_SELLER_INDUSTRY 
ORDER BY total_credit_amount DESC 
LIMIT 5""", con=engine)
st.dataframe(df_q19)

st.write("#Q20. Calculate the approval percentage for each contract type.")
df_q20 = pd.read_sql("""SELECT 
    NAME_CONTRACT_TYPE,
    ROUND(
        SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 
        2
    ) AS approval_percentage
FROM cra_cleaned_data
GROUP BY NAME_CONTRACT_TYPE;""", con=engine)
st.dataframe(df_q20)

st.write("***Thankyou***")