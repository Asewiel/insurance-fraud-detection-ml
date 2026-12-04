\*\*OpenAI API Key Kurulumu\*\*



Projenin Agent 3 (LLM Insight \& Executive Reporting) bileşeni OpenAI API kullanmaktadır.



1\. `.streamlit` → `secrets.toml.example` dosyasını kopyala.

2\. Kopyanın adını `secrets.toml` yap.

3\. İçine kendi API key'ini yaz:



```toml

OPENAI\_API\_KEY = "BURAYA\_KENDI\_OPENAI\_API\_KEYINIZI\_YAZIN"

Terminal:

pip install -r requirements.txt

python -m streamlit run proje.py



**streamlit açıldıktan sonra sol tarafta eklenilmesi gereken csv dosyasına zip içinde bulundan data dosyasından fraud\_oracle.csv seçilip ilerlenmelidir!!!**

