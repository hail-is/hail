# Databases that ran 116 before it was edited have batch_updates' primary key widened to
# (batch_id, update_id, start_job_group_id, start_job_id). MySQL 8.4 won't accept that as the parent key
# of the foreign keys that reference batch_updates(batch_id, update_id), so narrow it back. update_id is
# unique per batch, so the narrower key holds. A no-op on databases that ran the edited 116.

DROP PROCEDURE IF EXISTS narrow_batch_updates_primary_key;

DELIMITER $$

CREATE PROCEDURE narrow_batch_updates_primary_key()
BEGIN
  DECLARE pk_columns TEXT;

  SELECT GROUP_CONCAT(COLUMN_NAME ORDER BY SEQ_IN_INDEX) INTO pk_columns
  FROM information_schema.STATISTICS
  WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'batch_updates' AND INDEX_NAME = 'PRIMARY';

  IF pk_columns <> 'batch_id,update_id' THEN
    ALTER TABLE batch_updates DROP PRIMARY KEY, ADD PRIMARY KEY (`batch_id`, `update_id`), ALGORITHM=INPLACE, LOCK=NONE;
  END IF;
END $$

DELIMITER ;

SET foreign_key_checks = 0;
CALL narrow_batch_updates_primary_key();
SET foreign_key_checks = 1;

DROP PROCEDURE narrow_batch_updates_primary_key;
