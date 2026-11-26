"""
We are building the backend that tracks questions sent to the bank's RAG assistant. 
When a user submits a question, the service creates a Query for that user's team. One team submits many queries.
Definitions:
A "Query" is one user question. It has a query_id, a team_id, and a submitted_at time (milliseconds since the start of the day).
A "Stage" is a pipeline event recorded for the query: RETRIEVED, RERANKED, ANSWERED or FAILED. (Used from Question 2 onward.)
A "QueryTracker" is the class used to manage all queries for the day.

What the code does today: 
QueryTracker keeps every Query in a list. 
--add_query() registers a query, 
--get_query() is meant to return the query with a given ID (or None), and 
--get_team_queries() returns the IDs of all queries from one team, sorted ascending.

Two tasks:
Read through and understand the code below. 
Take as much time as you need, and feel free to run it.
One of the tests is not passing due to a bug. 
Make the necessary change to QueryTracker to fix it.
"""

"""
Query-----> Query(query_id, team_id, submitted_at)
Stage-----> Stage(Enum): RETRIEVED, RERANKED, ANSWERED, FAILED
QueryTracker-----> QueryTracker: add_query(), get_query(), get_team_queries()
"""


import unittest
from enum import Enum
 
 
class Stage(Enum):
   RETRIEVED = 1
   RERANKED = 2
   ANSWERED = 3
   FAILED = 4

class Query:
   """Data about a single user question sent to the RAG assistant."""
 
   def __init__(self, query_id, team_id, submitted_at):
       self.query_id = query_id
       self.team_id = team_id
       self.submitted_at = submitted_at  # milliseconds since the start of the day
 
   def __eq__(self, other):
       if not isinstance(other, self.__class__):
           return False
       return (
           self.query_id == other.query_id
           and self.team_id == other.team_id
           and self.submitted_at == other.submitted_at
       )
 
   def __str__(self):
       return f"Query {self.query_id} (team {self.team_id}) submitted={self.submitted_at}"


Test_Query = Query(1, 101, 300)
print("Query ID:", Test_Query.query_id) 
print("Team ID:", Test_Query.team_id)
print("Submitted at:", Test_Query.submitted_at)

 
 
class QueryTracker:
   """Tracks RAG queries for the day, and methods the platform team uses to query them."""
 
   def __init__(self):
       self.queries = []
       self.events={}
 
   def add_query(self, query):
       """Register a query for the current day."""
       self.queries.append(query)
 
   def get_query(self, query_id):
       """Returns the query with the given ID, or None if there is no such query."""
       for query in self.queries:
           if query.query_id == query_id:
               return query
       return None
 
   def get_team_queries(self, team_id):
       """Returns the IDs of all queries from the given team, sorted in ascending order."""
       result = []
       for query in self.queries:
           if query.team_id == team_id:
               result.append(query.query_id)
       result.sort()
       return result

   def add_events(self, query_id, events):
        query = self.get_query(query_id)
        if query is None:
            return 0
        count = 0

        for stage, timestamp in events:

            if timestamp < query.submitted_at:
                continue

            if (stage, timestamp) in self.events[query_id]:
                continue

            self.events[query_id].append((stage, timestamp))
            count += 1

        return count

   def get_current_stage(self,query_id):
       query = self.get_query(query_id)
       if query is None:
           return None
       
       events = self.events.get(query_id, [])
       if not events:
           return None

       current_event=None

       for stage,timestamp in events:
           if  current_event is None:
               current_event=(stage,timestamp)
           elif timestamp>current_event[1]:
               current_event=(stage,timestamp)
           elif timestamp==current_event[1] and stage.value>current_event[0].value:
               current_event=(stage,timestamp)

       if current_event is None:
           return None
       return current_event[0]

   
   
Test_Tracker = QueryTracker()
Test_Tracker.add_query(Query(2, 201, 300))
Test_Tracker.add_query(Query(3, 201, 400))

print("Get Query",Test_Tracker.get_query(3))  # Should return the first query for team 201
print("Get Team Queries",Test_Tracker.get_team_queries(201))  # Should return the IDs of all queries for team 201

Test_Tracker.add_events(
    3,[
        (Stage.RETRIEVED,200),
        (Stage.RERANKED,300),
        (Stage.ANSWERED,300),
    ]
)


Test_Tracker.add_events(
    4,[
        (Stage.RETRIEVED,200),
        (Stage.RERANKED,100),
        (Stage.ANSWERED,500),
    ]
)

Test_Tracker.add_events(
    5,[
        (Stage.RETRIEVED,100),
        (Stage.RERANKED,100),
        (Stage.ANSWERED,100),
    ]
)

Test_Tracker.add_events(
    6,[
        (Stage.RETRIEVED,100),
        (Stage.ANSWERED,100),
    ]
)
print("3",Test_Tracker.get_current_stage(3))
print("4",Test_Tracker.get_current_stage(4))
print("5",Test_Tracker.get_current_stage(5))
print("6",Test_Tracker.get_current_stage(6))


def test_add_events(self):
   """Test add_events."""
   tracker = QueryTracker()
   tracker.add_query(Query(10, 1, 100))
   tracker.add_query(Query(20, 1, 0))
   self.assertEqual(tracker.add_events(10, [(Stage.RETRIEVED, 150), (Stage.RERANKED, 400)]), 2)
   # (RETRIEVED, 150) already stored -> only (ANSWERED, 2100) is new.
   self.assertEqual(tracker.add_events(10, [(Stage.RETRIEVED, 150), (Stage.ANSWERED, 2100)]), 1)
   # Within-batch duplicate is stored once.
   self.assertEqual(tracker.add_events(20, [(Stage.RETRIEVED, 30), (Stage.RETRIEVED, 30)]), 1)
   # Event before the query was submitted (clock skew) is rejected.
   self.assertEqual(tracker.add_events(10, [(Stage.FAILED, 50)]), 0)
   # Unknown query: nothing stored.
   self.assertEqual(tracker.add_events(999, [(Stage.RETRIEVED, 1)]), 0)

"""
class TestSuite(unittest.TestCase):
   def test_query(self):
       """"""
       q = Query(1, 12, 900)
       self.assertEqual(q.query_id, 1)
       self.assertEqual(q.team_id, 12)
       self.assertEqual(q.submitted_at, 900)
       print("Test_query",q)
 
   def test_get_query(self):
       tracker = QueryTracker()
       first = Query(1, 7, 0)
       second = Query(7, 1, 100)
       third = Query(3, 9, 200)
       tracker.add_query(first)
       tracker.add_query(second)
       tracker.add_query(third)
       # Lookup is by team ID - team 1 owns 'second', not 'first'.
       print(self.assertEqual(tracker.get_query(7), first))
       print(self.assertEqual(tracker.get_query(1), second))
       print(self.assertEqual(tracker.get_query(9), third))
       # Unknown team returns None.
       #self.assertIsNone(tracker.get_query(42))
       # An empty tracker returns None.
       #self.assertIsNone(QueryTracker().get_query(1))

Test_Suite = TestSuite()
print(Test_Suite.test_query())
print(Test_Suite.test_get_query())

"""