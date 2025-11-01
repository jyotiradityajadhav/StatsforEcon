import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


df = pd.read_csv('Clubs Participation and Academic Performance (Responses) - TRASH SHEET.csv')

print("Dataset shape:", df.shape)
print("\nColumn names:")
for i, col in enumerate(df.columns):
    print(f"{i}: {col}")


club_members = df[df['Are you part of any clubs/societies/ministries/student government bodies?'] == 'Yes']
print(f"\nTotal club members: {len(club_members)}")


print("\nFirst few rows of club members data:")
print(club_members.iloc[:, 7:15].head(10))  


cgpa_column = 'What range does your CGPA fall in?.1'


known_gpa_members = club_members[club_members[cgpa_column] != 'IDK my GPA yet (I\'m a first year)']
known_gpa_members = known_gpa_members[~known_gpa_members[cgpa_column].isna()]

print(f"\nClub members with known GPA: {len(known_gpa_members)}")
print("CGPA values found:")
print(known_gpa_members[cgpa_column].value_counts())

gpa_mapping = {
    '0.0 – 0.5': 0.25,
    '0.51 – 1.0': 0.755,
    '1.01 – 1.5': 1.255,
    '1.51 – 2.0': 1.755,
    '2.01 – 2.5': 2.255,
    '2.51 – 3.0': 2.755,
    '3.01 – 3.5': 3.255,
    '3.51 – 4.0': 3.755
}


known_gpa_members = known_gpa_members.copy()
known_gpa_members['CGPA_midpoint'] = known_gpa_members[cgpa_column].map(gpa_mapping)


clubs_column = df.columns[7]
print(f"\nUsing column for number of clubs: '{clubs_column}'")


known_gpa_members['Num_clubs'] = pd.to_numeric(known_gpa_members[clubs_column], errors='coerce')


clean_data = known_gpa_members.dropna(subset=['Num_clubs', 'CGPA_midpoint'])

print(f"\nFinal data points for analysis: {len(clean_data)}")
print("\nSample of clean data (showing relevant columns):")
print(clean_data[[clubs_column, cgpa_column, 'Num_clubs', 'CGPA_midpoint']].head(10))

if len(clean_data) == 0:
    print("\nERROR: No data points available for analysis!")
    print("Please check the column names and data structure.")
else:
 
    plt.figure(figsize=(12, 8))

   
    plt.scatter(clean_data['Num_clubs'], clean_data['CGPA_midpoint'], 
               alpha=0.6, s=60, color='steelblue', edgecolors='white', linewidth=0.5)

    
    z = np.polyfit(clean_data['Num_clubs'], clean_data['CGPA_midpoint'], 1)
    p = np.poly1d(z)
    plt.plot(clean_data['Num_clubs'], p(clean_data['Num_clubs']), "r--", alpha=0.8, linewidth=2)

    
    correlation = np.corrcoef(clean_data['Num_clubs'], clean_data['CGPA_midpoint'])[0,1]

  
    plt.xlabel('Number of Clubs/Societies', fontsize=12, fontweight='bold')
    plt.ylabel('CGPA (Midpoint of Range)', fontsize=12, fontweight='bold')
    plt.title(f'Correlation between Club Participation and Academic Performance\n(Correlation Coefficient: {correlation:.3f})', 
              fontsize=14, fontweight='bold')

    
    plt.ylim(0, 4.0)
    plt.yticks([0.25, 0.755, 1.255, 1.755, 2.255, 2.755, 3.255, 3.755],
               ['0.0-0.5', '0.51-1.0', '1.01-1.5', '1.51-2.0', '2.01-2.5', '2.51-3.0', '3.01-3.5', '3.51-4.0'])

    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    
    stats_text = f'''Statistics:
    Total points: {len(clean_data)}
    Mean clubs: {clean_data["Num_clubs"].mean():.2f}
    Mean GPA: {clean_data["CGPA_midpoint"].mean():.2f}
    Correlation: {correlation:.3f}'''

    plt.figtext(0.02, 0.02, stats_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))

    plt.show()

    print(f"\nAdditional Statistics:")
    print(f"Average number of clubs: {clean_data['Num_clubs'].mean():.2f}")
    print(f"Median number of clubs: {clean_data['Num_clubs'].median():.2f}")
    print(f"Average CGPA: {clean_data['CGPA_midpoint'].mean():.2f}")
    print(f"Correlation coefficient: {correlation:.3f}")

   
    plt.figure(figsize=(10, 6))
    

    clean_data['Clubs_binned'] = pd.cut(clean_data['Num_clubs'], 
                                       bins=[0, 1, 2, 3, 5, 10, 15],
                                       labels=['1', '2', '3', '4-5', '6-10', '11+'])
    
    sns.boxplot(x='Clubs_binned', y='CGPA_midpoint', data=clean_data)
    plt.title('Distribution of GPA by Number of Clubs (Grouped)')
    plt.xlabel('Number of Clubs (Grouped)')
    plt.ylabel('CGPA (Midpoint)')
    plt.tight_layout()
    plt.show()