"""A TT-only auxiliary index can be seeded from the complete core SQLite DB."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from data_processing.development.pipeline import merge_index

class MergeIndexTests(unittest.TestCase):
    def test_seeds_missing_core_tables_and_preserves_tt_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/"core.sqlite"; dest=root/"tt.sqlite"
            db=sqlite3.connect(source)
            db.executescript("""
            CREATE TABLE players(pid INTEGER PRIMARY KEY,username TEXT,alias TEXT);
            CREATE TABLE games(g INTEGER PRIMARY KEY,wn TEXT,bn TEXT,start INT,finish INT,
              base INT,inc INT,yw INT,jw INT,jb INT,hw INT,hb INT,rated INT,tour TEXT,bad TEXT,
              conflict INT DEFAULT 0);
            CREATE TABLE owners(pid INT,g INT,side INT,PRIMARY KEY(pid,g)) WITHOUT ROWID;
            INSERT INTO players VALUES (1,'one','one');
            INSERT INTO games VALUES (101,'one','two',100,200,300,0,0,1800,1900,1800,1900,1,'','',0);
            INSERT INTO owners VALUES (1,101,0);
            """)
            db.commit();db.close()
            db=sqlite3.connect(dest)
            db.execute("CREATE TABLE tt_events(event_id INT PRIMARY KEY,split TEXT)")
            db.execute("INSERT INTO tt_events VALUES (123,'test')")
            db.commit();db.close()
            merge_index(source,dest)
            db=sqlite3.connect(dest)
            self.assertEqual(db.execute("SELECT count(*) FROM games").fetchone()[0],1)
            self.assertEqual(db.execute("SELECT count(*) FROM players").fetchone()[0],1)
            self.assertEqual(db.execute("SELECT split FROM tt_events WHERE event_id=123").fetchone()[0],"test")
            db.close()
            merge_index(source,dest)
            db=sqlite3.connect(dest)
            self.assertEqual(db.execute("SELECT count(*) FROM games").fetchone()[0],1)
            db.close()

if __name__=="__main__": unittest.main()
