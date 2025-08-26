## how run
```sh 
pip install -r requirements.txt
```

# docker 
```sh
docker pull container-registry.oracle.com/database/free:latest  
docker compose up -d --build 

```





# run fastapi
```sh
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

# test 
```sh
curl -X POST http://localhost:8000/vector/documents \
  -H "Content-Type: application/json" \
  -d '{
        "id": "doc_test_001",
        "text": "This is a sample document to test the embedding upsert flow."
      }'

```
# oracal_vactor_database_fastapi


```sh
curl -X POST http://localhost:8000/vector/documents \
  -H "Content-Type: application/json" \
  -d '{
        "id": "doc_test_001",
        "text": "This is a sample document to test the embedding upsert flow."
      }'


```

---
```sh
curl -X POST http://localhost:8000/vector/batch-upsert \
  -H "Content-Type: application/json" \
  -d '{"source":"mysql"}'

```
---
```sh
curl -X POST "http://localhost:8000/vector/batch-upsert" \
  -H "Content-Type: application/json" \
  -d '{"source": "csv", "csv_path": "article_links_cleaned.csv"}'

```


# test search score 
```sh
 curl -X POST "http://localhost:8000/relevance/score"   -H "Content-Type: application/json"   -d '{
    "id": "157025",
    "title": "המשבר בין ישראל לארה\"ב - מה עומד מאחורי חילוקי הדעות?",
    "subtitle": "המתיחות גוברת – כל הפרטים בפנים",
    "first_paragraph": "המשבר המדיני בין ישראל לארה״ב מחריף...",
    "category": "חדשות"
  }'
  ```

# histore search 
```sh
curl -X POST "http://localhost:8000/relevance/score" \
  -H "Content-Type: application/json" \
  -d '{
    "current_article": {
      "id": "164932",
      "title": "נתניהו: מצפה מהאופוזיציה לגנות את ההסתה נגדי ב...",
      "subtitle": "נתניהו אמר את הדברים בתגובה לדברי ההסתה של אל\"...",
      "first_paragraph": "הלילה, לפני שהמריא ארצה מפריז, הגיב ראש הממשלה...",
      "category": "חדשות"
    },
    "history": [
      {
        "id": "164928",
        "title": "עתיד הצנטריפוגות: הסוגיה החשובה שלא נכנסה להצע...",
        "subtitle": "ההצעה שהעבירה איראן לארה\"ב במסגרת שיחות הגרעין...",
        "first_paragraph": "אלינור פבריקר",
        "category": "כלכל"
      },
      {
        "id": "164925",
        "title": "נתניהו: מצפה מהאופוזיציה לגנות את ההסתה נגדי ב...",
        "subtitle": "נתניהו אמר את הדברים בתגובה לדברי ההסתה של אל\"...",
        "first_paragraph": "הלילה, לפני שהמריא ארצה מפריז, הגיב ראש הממשלה...",
        "category": ""
      }
    ]
  }'
```
---


--- 

# test all workflow
```sh
curl -X POST "http://localhost:8000/recommend-articles" \
  -H "Content-Type: application/json" \
  -d '{
        "user_id": "1385791256.1754833189",
        "current_article": {
          "id": "12345",
          "title": "הכותרת הנוכחית של הכתבה",
          "subtitle": "תקציר קצר",
          "first_paragraph": "פסקת פתיחה של הכתבה",
          "category": "politics"
        }
      }'
```

      ----


# all procec

      ```sh

curl -sS 'http://localhost:8000/recommend-articles?top_k=5' \
  -H 'Content-Type: application/json; charset=utf-8' \
  --data-binary @- <<'JSON'
{
  "user_id": "200864362.1746701851",
  "current_article": {
    "id": "156481",
    "title": "עד למינוי ראש השב״כ: סגנו ישמש כממלא מקום",
    "subtitle": "נתניהו יראיין מועמדים לתפקיד ראש השב״כ הקבוע, אך כייוון שההליך יימשך עד לאחר סיום תפקידו של רונן בר - סגן ראש השב״כ ימונה באופן זמני לעמוד בראש הארגון",
    "first_paragraph": "אחרי שביום שני בבוקר, הודיעה לשכת ראש הממשלה על הכוונה למנות את האלוף במיל אלי שרביט לתפקיד ראש השב״כ, לאחר סיום תפקידו של רונן בר, ואחרי שלמחרת – ביום שלישי בבוקר הודיע ראש הממשלה כי המינוי של שרביט לא ייצא בסופו של דבר לפועל, הבוקר (רביעי) נמסר מהלשכה כי נתניהו ממשיך לראיין מועמדים לתפקיד ראש השב״כ, כולל מועמדים שכבר ראיין. על פי ההודעה מיום שני, ישנם שבעה מועמדים, אך אחד מהם הוא האלוף שרביט.",
    "category": "news"
  }
}
JSON

```

----
# all procec
```sh

curl -sS 'http://localhost:8000/recommend-articles?top_k=5' \
  -H 'Content-Type: application/json; charset=utf-8' \
  --data-binary @- <<'JSON'
{
  "user_id": "904320131.1755253952",
  "current_article": {
    "id": "news/827093",
    "title": "מפתח התוכנית לתקיפת ארה\"ב באיראן: \"תקיפה אמריקנית לא תכוון רק למתקני הגרעין\"",
    "subtitle": "מפקד פיקוד המרכז של צבא ארה\"ב וראש ה-CIA לשעבר, דיוויד פטראוס, התראיין לערוץ הפרסי-לונדוני Iran International ותיאר את ההיערכות האמריקנית לתקיפה באיראן ולתגובה האיראנית שתגיע ונתן קרדיט לישראל",
    "first_paragraph": "בימים האחרונים הציב הצבא האמריקני מפציצים ארוכי טווח ומכליות תדלוק אוויריות במיקום אסטרטגי באוקיינוס ההודי, מהלך דומה לפעולות שקדמו להפצצות אמריקניות באפגניסטן ובעיראק בתחילת שנות ה-2000. בנוסף, ארה\"ב הציבה בישראל מערכת הגנה אווירית מסוג THAAD, כהכנה למתקפת תגובה איראנית.",
    "category": "news"
  }
}
JSON

      ```


---
```sh
SELECT
    user_pseudo_id,
    event_date,
    event_timestamp,
    event_params,


    
    -- Add other relevant event parameters or user properties
FROM
    `makorrishon-big-query.analytics_362874204.events_20250816` -- Replace with your project and dataset
WHERE
   event_name = 'page_view'
   and user_pseudo_id = '904320131.1755253952'
ORDER BY
    event_timestamp;
    ```