-- ============================================================
-- init.sql  (Oracle 23ai Free) — Idempotent bootstrap
-- Ensures: PDB context, APP_USER, table, trigger, indexes, patches
-- Adds VECTOR columns if missing, a safe validator function to
-- gate BLOB→VECTOR conversion (prevents ORA-51873 at query time).
-- Includes backfill to *_V columns and cleanup of corrupt BLOBs.
-- ============================================================

DEFINE PDB_NAME      = FREEPDB1;
DEFINE APP_USER      = APP_USER;
DEFINE APP_USER_PWD  = AppPassword123;
DEFINE VEC_DIM       = 384;

PROMPT → Using PDB=&PDB_NAME, USER=&APP_USER, VEC_DIM=&VEC_DIM

-- Switch to PDB if needed
DECLARE v_con VARCHAR2(128);
BEGIN
  SELECT sys_context('USERENV','CON_NAME') INTO v_con FROM dual;
  IF UPPER(v_con) <> UPPER('&PDB_NAME') THEN
    EXECUTE IMMEDIATE 'ALTER SESSION SET CONTAINER = '||UPPER('&PDB_NAME');
  END IF;
END;
/
PROMPT ✅ Session set to PDB &PDB_NAME

-- Avoid password expiry
BEGIN
  EXECUTE IMMEDIATE 'ALTER PROFILE DEFAULT LIMIT PASSWORD_LIFE_TIME UNLIMITED';
EXCEPTION WHEN OTHERS THEN NULL;
END;
/
PROMPT ✅ Password lifetime set to UNLIMITED

-- Ensure APP_USER exists and has privileges
DECLARE v_exists NUMBER := 0;
BEGIN
  SELECT COUNT(*) INTO v_exists FROM dba_users WHERE username = UPPER('&APP_USER');
  IF v_exists = 0 THEN
    EXECUTE IMMEDIATE
      'CREATE USER '||UPPER('&APP_USER')||
      ' IDENTIFIED BY "'||REPLACE('&APP_USER_PWD','"','""')||'"';
  ELSE
    EXECUTE IMMEDIATE
      'ALTER USER '||UPPER('&APP_USER')||
      ' IDENTIFIED BY "'||REPLACE('&APP_USER_PWD','"','""')||'" ACCOUNT UNLOCK';
  END IF;
  BEGIN EXECUTE IMMEDIATE 'GRANT CREATE SESSION TO '||UPPER('&APP_USER'); EXCEPTION WHEN OTHERS THEN NULL; END;
  BEGIN EXECUTE IMMEDIATE 'GRANT CREATE TABLE, CREATE VIEW, CREATE SEQUENCE, CREATE PROCEDURE TO '||UPPER('&APP_USER'); EXCEPTION WHEN OTHERS THEN NULL; END;
  BEGIN EXECUTE IMMEDIATE 'ALTER USER '||UPPER('&APP_USER')||' DEFAULT TABLESPACE USERS'; EXCEPTION WHEN OTHERS THEN NULL; END;
  BEGIN EXECUTE IMMEDIATE 'ALTER USER '||UPPER('&APP_USER')||' QUOTA UNLIMITED ON USERS'; EXCEPTION WHEN OTHERS THEN NULL; END;
END;
/
PROMPT ✅ User ensured/unlocked/password set for &APP_USER

ALTER SESSION SET CURRENT_SCHEMA = &APP_USER;

-- Create table if missing (with VECTOR cols)
DECLARE n INTEGER := 0;
BEGIN
  SELECT COUNT(*) INTO n FROM user_tables WHERE table_name = 'DOCUMENTS_VECTORS';
  IF n = 0 THEN
    EXECUTE IMMEDIATE q'[
      CREATE TABLE documents_vectors (
        id                           VARCHAR2(100) PRIMARY KEY,
        title                        CLOB,
        subtitle                     CLOB,
        first_paragraph              CLOB,
        embedding_title              BLOB,
        embedding_subtitle           BLOB,
        embedding_first_paragraph    BLOB,
        embedding_title_v            VECTOR(&VEC_DIM, FLOAT32),
        embedding_subtitle_v         VECTOR(&VEC_DIM, FLOAT32),
        embedding_first_paragraph_v  VECTOR(&VEC_DIM, FLOAT32),
        url_path                     VARCHAR2(1024),
        article_id                   VARCHAR2(64)
          GENERATED ALWAYS AS (
            CAST(REGEXP_SUBSTR(url_path, '(\d{4,})(?!.*\d)') AS VARCHAR2(64))
          ) VIRTUAL,
        metadata                     CLOB CHECK (metadata IS JSON),
        created_at                   TIMESTAMP DEFAULT SYSTIMESTAMP
      )
    ]';
  END IF;
END;
/
PROMPT ✅ Table DOCUMENTS_VECTORS ensured (create path)

-- Ensure URL_PATH & ARTICLE_ID exist
DECLARE v_has_url NUMBER := 0; v_has_aid NUMBER := 0;
BEGIN
  SELECT COUNT(*) INTO v_has_url FROM user_tab_columns WHERE table_name='DOCUMENTS_VECTORS' AND column_name='URL_PATH';
  IF v_has_url = 0 THEN
    EXECUTE IMMEDIATE 'ALTER TABLE documents_vectors ADD (url_path VARCHAR2(1024))';
  END IF;

  SELECT COUNT(*) INTO v_has_aid FROM user_tab_columns WHERE table_name='DOCUMENTS_VECTORS' AND column_name='ARTICLE_ID';
  IF v_has_aid = 0 THEN
    EXECUTE IMMEDIATE q'[
      ALTER TABLE documents_vectors
      ADD (article_id VARCHAR2(64)
           GENERATED ALWAYS AS (
             CAST(REGEXP_SUBSTR(url_path, '(\d{4,})(?!.*\d)') AS VARCHAR2(64))
           ) VIRTUAL)
    ]';
  END IF;
END;
/
PROMPT ✅ Columns URL_PATH & ARTICLE_ID ensured

-- Ensure VECTOR columns exist even if the table pre-dates them
DECLARE c_title NUMBER := 0; c_sub NUMBER := 0; c_para NUMBER := 0;
BEGIN
  SELECT COUNT(*) INTO c_title FROM user_tab_columns WHERE table_name='DOCUMENTS_VECTORS' AND column_name='EMBEDDING_TITLE_V';
  IF c_title = 0 THEN
    EXECUTE IMMEDIATE 'ALTER TABLE documents_vectors ADD (embedding_title_v VECTOR(&VEC_DIM, FLOAT32))';
  END IF;

  SELECT COUNT(*) INTO c_sub FROM user_tab_columns WHERE table_name='DOCUMENTS_VECTORS' AND column_name='EMBEDDING_SUBTITLE_V';
  IF c_sub = 0 THEN
    EXECUTE IMMEDIATE 'ALTER TABLE documents_vectors ADD (embedding_subtitle_v VECTOR(&VEC_DIM, FLOAT32))';
  END IF;

  SELECT COUNT(*) INTO c_para FROM user_tab_columns WHERE table_name='DOCUMENTS_VECTORS' AND column_name='EMBEDDING_FIRST_PARAGRAPH_V';
  IF c_para = 0 THEN
    EXECUTE IMMEDIATE 'ALTER TABLE documents_vectors ADD (embedding_first_paragraph_v VECTOR(&VEC_DIM, FLOAT32))';
  END IF;
END;
/
PROMPT ✅ VECTOR columns ensured (ALTER path)

-- Safe validator: returns 1 only if BLOB->VECTOR( dim=VEC_DIM, FLOAT32 ) works; else 0
CREATE OR REPLACE FUNCTION is_valid_vector_blob(p_blob BLOB, p_dim PLS_INTEGER)
  RETURN NUMBER DETERMINISTIC
IS
  v_dim PLS_INTEGER;
BEGIN
  IF p_blob IS NULL THEN
    RETURN 0;
  END IF;
  IF DBMS_LOB.getlength(p_blob) != p_dim*4 THEN
    RETURN 0;
  END IF;

  -- Try conversion; trap any error locally to avoid bubbling ORA-51873.
  EXECUTE IMMEDIATE
    'SELECT VECTOR_DIMENSION(TO_VECTOR(:b, :d, FLOAT32)) FROM dual'
    INTO v_dim USING p_blob, p_dim;

  IF v_dim = p_dim THEN
    RETURN 1;
  ELSE
    RETURN 0;
  END IF;
EXCEPTION
  WHEN OTHERS THEN
    RETURN 0;
END;
/
PROMPT ✅ Created is_valid_vector_blob(p_blob, p_dim)

-- Trigger: convert BLOBs to VECTOR at write time (prevents bad rows persisting)
-- (Uses validator to avoid exceptions on corrupt BLOBs)
CREATE OR REPLACE TRIGGER trg_documents_vectors_blob2vec
BEFORE INSERT OR UPDATE ON documents_vectors
FOR EACH ROW
BEGIN
  IF :NEW.embedding_title IS NOT NULL THEN
    IF is_valid_vector_blob(:NEW.embedding_title, &VEC_DIM) = 1 THEN
      :NEW.embedding_title_v := TO_VECTOR(:NEW.embedding_title, &VEC_DIM, FLOAT32);
    ELSE
      :NEW.embedding_title_v := NULL;
    END IF;
  END IF;

  IF :NEW.embedding_subtitle IS NOT NULL THEN
    IF is_valid_vector_blob(:NEW.embedding_subtitle, &VEC_DIM) = 1 THEN
      :NEW.embedding_subtitle_v := TO_VECTOR(:NEW.embedding_subtitle, &VEC_DIM, FLOAT32);
    ELSE
      :NEW.embedding_subtitle_v := NULL;
    END IF;
  END IF;

  IF :NEW.embedding_first_paragraph IS NOT NULL THEN
    IF is_valid_vector_blob(:NEW.embedding_first_paragraph, &VEC_DIM) = 1 THEN
      :NEW.embedding_first_paragraph_v := TO_VECTOR(:NEW.embedding_first_paragraph, &VEC_DIM, FLOAT32);
    ELSE
      :NEW.embedding_first_paragraph_v := NULL;
    END IF;
  END IF;
END;
/
SHOW ERRORS TRIGGER trg_documents_vectors_blob2vec
PROMPT ✅ Trigger ensured

-- ========= Backfill VECTOR columns from valid BLOBs =========
UPDATE documents_vectors
SET
  embedding_title_v           = CASE WHEN is_valid_vector_blob(embedding_title,           &VEC_DIM)=1 THEN TO_VECTOR(embedding_title,           &VEC_DIM, FLOAT32) END,
  embedding_subtitle_v        = CASE WHEN is_valid_vector_blob(embedding_subtitle,        &VEC_DIM)=1 THEN TO_VECTOR(embedding_subtitle,        &VEC_DIM, FLOAT32) END,
  embedding_first_paragraph_v = CASE WHEN is_valid_vector_blob(embedding_first_paragraph, &VEC_DIM)=1 THEN TO_VECTOR(embedding_first_paragraph, &VEC_DIM, FLOAT32) END;
COMMIT;
PROMPT ✅ Backfill to *_V columns completed

-- Vector indexes (HNSW) — idempotent
BEGIN
  EXECUTE IMMEDIATE 'CREATE VECTOR INDEX doc_emb_title_hnsw  ON documents_vectors (embedding_title_v)           ORGANIZATION INMEMORY NEIGHBOR GRAPH DISTANCE COSINE';
EXCEPTION WHEN OTHERS THEN IF SQLCODE != -955 THEN RAISE; END IF;
END;
/
BEGIN
  EXECUTE IMMEDIATE 'CREATE VECTOR INDEX doc_emb_subtitle_hnsw ON documents_vectors (embedding_subtitle_v)        ORGANIZATION INMEMORY NEIGHBOR GRAPH DISTANCE COSINE';
EXCEPTION WHEN OTHERS THEN IF SQLCODE != -955 THEN RAISE; END IF;
END;
/
BEGIN
  EXECUTE IMMEDIATE 'CREATE VECTOR INDEX doc_emb_para_hnsw    ON documents_vectors (embedding_first_paragraph_v) ORGANIZATION INMEMORY NEIGHBOR GRAPH DISTANCE COSINE';
EXCEPTION WHEN OTHERS THEN IF SQLCODE != -955 THEN RAISE; END IF;
END;
/
PROMPT ✅ Vector indexes ensured

-- ARTICLE_ID index
BEGIN
  EXECUTE IMMEDIATE 'CREATE INDEX idx_documents_vectors_article_id ON documents_vectors (article_id)';
EXCEPTION WHEN OTHERS THEN IF SQLCODE != -955 THEN RAISE; END IF;
END;
/
PROMPT ✅ ARTICLE_ID index ensured

-- ========= Cleanup invalid BLOBs (optional but recommended) =========
UPDATE documents_vectors
SET embedding_title = NULL
WHERE DBMS_LOB.getlength(embedding_title) = &VEC_DIM*4
  AND is_valid_vector_blob(embedding_title, &VEC_DIM) = 0;

UPDATE documents_vectors
SET embedding_subtitle = NULL
WHERE DBMS_LOB.getlength(embedding_subtitle) = &VEC_DIM*4
  AND is_valid_vector_blob(embedding_subtitle, &VEC_DIM) = 0;

UPDATE documents_vectors
SET embedding_first_paragraph = NULL
WHERE DBMS_LOB.getlength(embedding_first_paragraph) = &VEC_DIM*4
  AND is_valid_vector_blob(embedding_first_paragraph, &VEC_DIM) = 0;

COMMIT;
PROMPT ✅ Cleaned up invalid BLOBs

-- Stats
BEGIN
  DBMS_STATS.GATHER_TABLE_STATS(USER, 'DOCUMENTS_VECTORS', estimate_percent => DBMS_STATS.AUTO_SAMPLE_SIZE);
EXCEPTION WHEN OTHERS THEN NULL;
END;
/
PROMPT ✅ Stats gathered

-- ========= Sanity: function exists, columns exist, HNSW exists =========
SELECT owner, object_name, object_type
FROM all_objects
WHERE object_name = 'IS_VALID_VECTOR_BLOB'
  AND owner = USER;

SELECT column_name, data_type
FROM user_tab_columns
WHERE table_name='DOCUMENTS_VECTORS'
  AND column_name LIKE 'EMBEDDING%_V';

SELECT index_name, index_type
FROM user_indexes
WHERE table_name='DOCUMENTS_VECTORS'
  AND index_name LIKE 'DOC_EMB%HNSW';

-- Quick query-level sanity (should NOT raise ORA-51873)
SELECT id
FROM (
  SELECT /*+ NO_MERGE */ *
  FROM documents_vectors
  WHERE DBMS_LOB.getlength(embedding_title)=&VEC_DIM*4
    AND is_valid_vector_blob(embedding_title,&VEC_DIM)=1
) t
ORDER BY VECTOR_DISTANCE(
         TO_VECTOR(t.embedding_title,&VEC_DIM,FLOAT32),
         TO_VECTOR('[0,0, ... ,0]',&VEC_DIM,FLOAT32))
FETCH FIRST 1 ROW ONLY;

-- Final info
SELECT sys_context('USERENV','CON_NAME') AS con_name FROM dual;
SELECT username, account_status FROM user_users;
PROMPT 🎉 READY: &APP_USER in &PDB_NAME; schema fully prepared
