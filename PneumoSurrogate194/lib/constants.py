import resource
SIGMA_MM = 1.0

EXTREM_MM = 2.0

DOME_MM = 10.0

def rss_gb():

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
