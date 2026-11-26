import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2sql.config import Config, Features  # noqa: E402
from t2sql.db.sqlite import SQLiteAdapter  # noqa: E402

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, state TEXT, signup_date DATE);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, total_amount REAL, status TEXT, order_date DATE,
                     FOREIGN KEY (customer_id) REFERENCES customers(id));
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, qty INTEGER,
                          FOREIGN KEY (order_id) REFERENCES orders(id), FOREIGN KEY (product_id) REFERENCES products(id));
INSERT INTO customers VALUES (1,'Ann','CHARLESTON','SC','2024-01-05'),(2,'Bob','Boston','MA','2024-02-11'),
  (3,'Cy','CHARLESTON','SC','2024-03-02'),(4,'Di','Denver','CO','2024-03-20');
INSERT INTO products VALUES (1,'Widget','tools',9.5),(2,'Gadget','toys',20.0),(3,'Doohickey','tools',5.0);
INSERT INTO orders VALUES (1,1,100.0,'paid','2024-04-01'),(2,1,50.0,'paid','2024-04-09'),(3,2,75.0,'refunded','2024-05-01'),
  (4,3,20.0,'paid','2024-05-03'),(5,4,300.0,'paid','2024-06-01');
INSERT INTO order_items VALUES (1,1,2),(1,2,1),(2,3,4),(3,1,1),(4,2,1),(5,2,10);
"""


@pytest.fixture()
def db_path(tmp_path):
    p = tmp_path / "shop.sqlite"
    con = sqlite3.connect(p)
    con.executescript(SCHEMA)
    con.commit()
    con.close()
    return str(p)


@pytest.fixture()
def adapter(db_path):
    a = SQLiteAdapter(db_path)
    yield a
    a.close()


@pytest.fixture()
def cfg():
    c = Config()
    c.features = Features.preset("v3")
    c.budgets.learn_max_seconds = 30
    return c
