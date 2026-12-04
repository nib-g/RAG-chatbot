# RAG chattbot

En lokal chattbot som besvarar frågor med hjälp av text från en PDF-fil.
RAG (*Retrieval-Augmented Generation*) kombinerar sökning i dokumentet med
generering av ett svar. Gränssnittet visar även källhänvisningar med citat
och fysiska sidnummer, eller en orsak till att systemet avstår från att svara.

## Översikt

1. PDF:ens text läses per sida och delas i överlappande textutdrag.
2. Utdragen omvandlas till vektorer med `all-MiniLM-L6-v2` och lagras i
   en lokal Chroma-databas.
3. En fråga söker fram utdrag med både BM25 och vektorlikhet. Språkmodellen
   kan även skapa kompletterande sökfraser.
4. Träfflistorna varvas efter rang och dubbletter tas bort. Upp till fem
   utdrag används för att generera ett svar.
5. Svaret granskas mot utvalda citat, bland annat avseende källor, siffror,
   påståenden och frågetäckning. Vid vissa underkännanden görs ett nytt
   genereringsförsök.

Kontrollerna använder bland annat samma språkmodell som genererar svaret;
de är inte en oberoende garanti för korrekthet. Granska svar och citat mot
PDF:en. Varje fråga behandlas separat, utan tidigare samtal (chat history) som kontext.

Se [arkitektur, designval och evaluering](./ARKITEKTUR_OCH_EVALUERING.md)
för fyra diagram, motiveringar och resultat från genomförda jämförelser.

## Teknik

| Del | Teknik |
| --- | --- |
| Gränssnitt | Streamlit |
| Textutvinning och uppdelning | pypdf och LangChain text splitters |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Sökning | Chroma, BM25 och Snowball-stamning |
| Språkmodell | `gemma4:e2b` via lokal Ollama |
| Standardinställningar | 500 tecken per utdrag, 50 teckens överlapp, 5 träffar, kontextfönster 4096 |

## Förutsättningar

- Python 3.13 har använts i utvecklingsmiljön.
- Ollama ska vara installerat och köras lokalt.
- En egen textbaserad PDF med innehåll som användaren har rätt att använda.
- Internetanslutning behövs för att installera paket och hämta modeller första
  gången. Chatten använder därefter den lokalt cachade embeddingmodellen och
  en lokal Ollama-server.

`dataset.pdf` är en platshållare för PDF-filen och ingår inte i leveransen.
Lägg en PDF med det namnet i projektets rot, eller ändra `pdf` för
`requirements` i `rag_datasets.py` till filens namn. Indexet måste sedan
byggas för den valda PDF:en. För frågor om svenska dokument har denna
konfiguration inte verifierats; embeddingmodell och stamning är engelska.
Gränssnittets färdiga exempelfrågor är inte anpassade till en valfri PDF;
använd fritext för det egna innehållet.

## Installation och start

Kommandona nedan är för Windows PowerShell, körda i projektets rot.
Installationsflödet från en helt ny miljö är inte verifierat.

1. Skapa och aktivera en virtuell miljö:

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Installera beroenden för chatt och tester:

   ```powershell
   python -m pip install streamlit langchain-chroma langchain-huggingface langchain-core langchain-text-splitters chromadb pypdf nltk sentence-transformers psutil pytest
   ```

   Paketversionerna är inte låsta som en komplett miljö med dependencies (beroenden).

3. Starta Ollama och hämta språkmodellen:

   ```powershell
   ollama pull gemma4:e2b
   ```

4. Placera PDF-filen enligt anvisningen ovan. Bygg indexet och hämta
   embeddingmodellen till den aktuella användarens lokala cache:

   ```powershell
   python -c "from pathlib import Path; from langchain_huggingface import HuggingFaceEmbeddings; from rag_datasets import EMBEDDING_MODEL, open_dataset; open_dataset(Path.cwd(), 'requirements', HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL))"
   ```

   Indexet lagras i en `chroma_db_requirements_*`-mapp. Samma PDF-innehåll
   och indexinställningar återanvänder ett färdigt index. Om PDF-filen
   döps om men innehållet är oförändrat kan indexets källmetadata innehålla
   det gamla namnet: flytta då den gamla indexmappen åt sidan och bygg ett
   nytt index. Radera inte indexet om du behöver behålla det.

5. Starta gränssnittet:

   ```powershell
   python -m streamlit run .\rag_streamlit.py --server.address 127.0.0.1 --browser.gatherUsageStats false
   ```

   Öppna adressen som visas i terminalen, normalt `http://127.0.0.1:8501/`.
   Avsluta med `Ctrl+C`. Gränssnittet kan visas på engelska eller svenska;
   frågorna översätts inte automatiskt.

## Tester

Kör automatiserade tester med:

```powershell
python -m pytest .\test_rag_chat.py .\test_rag_datasets.py .\test_rag_streamlit.py .\test_rag_evaluate.py .\test_retrieval_eval.py .\test_blindtest_generate.py .\test_chunking.py -q
```

Testerna simulerar bland annat modellsvar och visar därför inte i sig hur
väl en verklig modell besvarar frågor om en viss PDF. Evalueringsverktygen
ger möjlighet att undersöka sökning, svar och källhänvisningar separat.
En tidigare jämförelse mellan hybridsökning och enbart vektorsökning samt
en jämförelse av chunkning beskrivs i arkitektur- och evalueringsdokumentet.

## Kodstruktur

| Fil | Ansvar |
| --- | --- |
| `rag_streamlit.py` | Chattgränssnitt |
| `rag_chat.py` | Sökning, svarsgenerering och källkontroller |
| `rag_datasets.py` | PDF-inställning, textuppdelning och indexering |
| `rag_web.py` | Alternativ lokal webbserver |
| `rag_evaluate.py` | Evaluering av chattsvar |
| `retrieval_eval.py` | Evaluering av sökresultat |
| `chunking_eval.py`, `chunking.py` | Verktyg för textuppdelning |
| `blindtest_generate.py` | Generering av separat testunderlag |
| `test_*.py` | Automatiserade tester och verktyg för evaluering |

## Källa och rättigheter

Delar av kodens exempel och tester bygger på *FR_NFR_dataset*, version 1,
av Sonali Sonali och Srinivasarao Thamada, publicerat 2024 av Mendeley Data:
<https://doi.org/10.17632/4ysx9fyzv4.1>.
Datasetet är licensierat under
[Creative Commons Erkännande 4.0 Internationell (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
Det ursprungliga kalkylbladet har exporterats till PDF; exempel och testdata
har valts ut och bearbetats för användning i projektet. Datasetet ingår inte
som PDF i leveransen.

Mendeley anger att material från tredje part i datasetet kan kräva ytterligare
tillstånd. Kontrollera rättigheterna innan datasetet eller utdrag publiceras.
Kontrollera även rättigheterna för andra PDF-filer som används eller delas.

## Känt fel

Ollama kan ibland returnera ogiltig JSON vid kontroll av svaret, varpå frågan
avbryts med ett felmeddelande. Felet har observerats sporadiskt; det är inte
fastställt att det orsakas av kallstart. Försök ställa frågan igen.
