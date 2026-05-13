class QueryExpansion:

    def expand_query(self, query):

        query = query.lower()

        if "peak load" in query:
            return query + " high traffic scalability load balancing concurrent users"

        elif "api security" in query:
            return query + " authentication rate limiting api gateway"

        elif "system reliability" in query:
            return query + " fault tolerance monitoring replication recovery"

        return query