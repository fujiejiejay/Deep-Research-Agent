-- PostgreSQL 的证据召回索引和可选向量列。
CREATE EXTENSION IF NOT EXISTS vector;
ALTER TABLE research_memory ADD COLUMN IF NOT EXISTS embedding vector(384);

-- 保留关键词路径，未配置向量模型时也可以召回证据。
CREATE INDEX IF NOT EXISTS research_memory_keywords
ON research_memory USING gin (to_tsvector('simple', document));
