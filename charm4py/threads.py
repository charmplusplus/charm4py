from greenlet import getcurrent
from . import _ckdyn


def _object_store():
    # imported lazily: charm4py.ray imports this module (ObjectRef is a Future)
    from .ray import api
    return api.get_object_store()

# Future IDs (fids) are carried as reference numbers inside Charm++
# CkCallback objects, which are 32 bits wide in the charm4py build of
# Charm++ (REFNUM_TYPE "unsigned int")
FIDMAXVAL = 2**32 - 2  # all ones is reserved (no reference number)


# Set by charm._unpack while it unpickles an object restored from a checkpoint
# (every Future unpickled then is from before the restart: Future.__setstate__
# marks it stale) and by charm._pack while it pickles an object for migration
# or a checkpoint (a stale Future may be kept in an object's state).
restoring_checkpoint = False
packing_object = False

STALE_FUTURE_MSG = 'this future was created before the restart and no longer exists'


class NotThreadedError(Exception):
    def __init__(self, msg):
        super(NotThreadedError, self).__init__(msg)
        self.message = msg


# NOTE: currently objects with active threads cannot migrate (they have to
# finish their threaded entry methods to do so). So, we can assume that
# the result of a non-collective future can be sent to the PE where the future
# was created. And therefore we don't need to include a proxy to the source
# chare when sending a future.
# Also, there is no situation currently where a collective future needs to
# be pickled (so again we don't need to include the proxy).
# See commit 25e2935 if need to resurrect code where proxies were included when
# futures were pickled.

class Future(object):

    _stale = False  # unpickled from a checkpoint: from before the restart (fid 0)

    def __init__(self, fid, gr, src, num_vals, store=False):
        self.fid = fid  # unique future ID within the process that created it
        self.gr = gr  # greenlet that created the future
        self.src = src  # PE where the future was created (not used for collective futures)
        self.nvals = num_vals  # number of values that the future expects to receive
        self.values = []  # values of the future
        self.blocked = False  # flag to check if creator thread is blocked on the future
        self.gotvalues = False  # flag to check if expected number of values have been received
        self.error = None  # if the future receives an Exception, it is set here
        if store:
            # the object's home PE, which tracks its locations, is the PE that
            # created the future (its owner, as in Ray): store_id >> 32
            self.store_id = (self.src << 32) + self.fid
        else:
            self.store_id = 0
        self.store = store
        self._requested = False
        self.num_borrowers = 0
        self.parent = None
        self.borrow_depth = 0

    def get(self):
        """ Blocking call on current entry method's thread to obtain the values of the
            future. If the values are already available then they are returned immediately.
        """
        from .charm import charm
        if self._stale:
            raise Charm4PyError(STALE_FUTURE_MSG)
        if self.store:
            return charm.get_future_value(self)
        else:
            if not self.gotvalues:
                self.blocked = True
                self.gr = getcurrent()
                self.values = threadMgr.pauseThread()

            if self.error is not None:
                raise self.error

            if self.nvals == 1:
                return self.values[0]
            return self.values

    def ready(self):
        return self.gotvalues

    def waitReady(self, f):
        self.blocked = 2

    def send(self, result=None):
        """ Send a value to this future. """
        if self._stale:
            raise Charm4PyError(STALE_FUTURE_MSG)
        if self.store:
            self.create_object(result)
        else:
            _ckdyn.future_set(self.src, self.fid, result)

    def __call__(self, result=None):
        self.send(result)

    def deposit(self, result):
        """ Deposit a value for this future. """
        self.values.append(result)
        if isinstance(result, Exception):
            self.error = result
        if len(self.values) == self.nvals:
            self.gotvalues = True
            return True
        return False

    def resume(self, threadMgr):
        if self.blocked == 2:
            # someone is waiting for future to become ready, signal by sending myself
            self.blocked = False
            threadMgr.resumeThread(self.gr, self)
        elif self.blocked:
            self.blocked = False
            # someone is waiting on the future, signal by sending the values
            threadMgr.resumeThread(self.gr, self.values)

    def lookup_location(self):
        from .charm import charm
        if not self.store:
            raise ValueError("Operation not supported for future not"
                             " stored in the object store")
        obj_store = _object_store()
        local_obj_store = obj_store[charm.myPe()].ckLocalBranch()
        return local_obj_store.lookup_location(self.store_id)
    
    def lookup_object(self):
        from .charm import charm
        if not self.store:
            raise ValueError("Operation not supported for future not"
                             " stored in the object store")
        obj_store = _object_store()
        local_obj_store = obj_store[charm.myPe()].ckLocalBranch()
        return local_obj_store.lookup_object(self.store_id)
    
    def delete_object(self):
        from .charm import charm
        if not self.store:
            raise ValueError("Operation not supported for future not"
                             " stored in the object store")
        obj_store = _object_store()
        obj_store[self.store_id >> 32].delete_remote_objects(self.store_id)
    
    def is_local(self):
        if not self.store:
            raise ValueError("Operation not supported for future not"
                             " stored in the object store")
        return not (self.lookup_object() is None)
    
    def create_object(self, obj):
        from .charm import charm
        if not self.store:
            raise ValueError("Operation not supported for future not"
                             " stored in the object store")
        obj_store = _object_store()
        local_obj_store = obj_store[charm.myPe()].ckLocalBranch()
        local_obj_store.create_object(self.store_id, obj)

    def request_object(self):
        if not self.store:
            raise ValueError("Operation not supported for future not"
                             " stored in the object store")
        if self._requested:
            return
        from .charm import charm
        obj_store = _object_store()
        obj_store[self.store_id >> 32].request_location_object(
            self.store_id, charm.myPe())
        self._requested = True

    def __getstate__(self):
        # keep track of how many copies of this future are sent. A copy notifies
        # its parent PE when it is deleted, naming this object by its borrow key:
        # one PE can hold several copies of the same stored future at the same
        # depth (one per message that carried it), so the key is per object, not
        # (store_id, depth). borrowed_futures keeps this object alive until every
        # copy made from it has notified.
        if self._stale:
            if not packing_object:
                raise Charm4PyError(STALE_FUTURE_MSG)
            # kept in the state of a migrating or checkpointed object: fid 0 keeps it stale
            return (0, self.src, self.store, self.borrow_depth, charm.myPe(), 0)
        self.num_borrowers += 1
        key = 0
        if self.store:
            key = self.__dict__.get('_borrow_key')
            if key is None:
                tm = charm.threadMgr
                tm.last_borrow_key += 1
                key = self._borrow_key = tm.last_borrow_key
            charm.threadMgr.borrowed_futures[(self.store_id, key)] = self
        return (self.fid, self.src, self.store, self.borrow_depth, charm.myPe(), key)

    def __setstate__(self, state):
        self.fid, self.src, self.store, self.borrow_depth, self.parent, self.parent_key = state
        if restoring_checkpoint or self.fid == 0:
            # from before the restart: its id may name a new future of the restarted
            # run, so it gets fid 0, which createFuture never allocates
            self.fid = 0
            self._stale = True
        self.borrow_depth += 1
        if self.store:
            self.store_id = (self.src << 32) + self.fid
        else:
            self.store_id = 0
        self._requested = False
        self.num_borrowers = 0

    def __del__(self):
        if self.store and not self._stale:
            if self.parent == None and self.num_borrowers == 0:
                # This is the owner, delete the object from the object store
                #print("Deleting owner", self.store_id)
                self.delete_object()
            else:
                # this is a borrower, notify its parent of the deletion
                #print("Deleting", self.store_id, "from", charm.myPe(), "sending notify to", self.parent)
                charm.thisProxy[self.parent].notify_future_deletion(self.store_id, self.parent_key)


def remote_future(pe, fid):
    """ The Future object for future `fid` of PE `pe`, as received in a message
        (a FUTURE slot). Sending to it sets the future on its PE. """
    f = Future.__new__(Future)
    f.fid = fid
    f.gr = None
    f.src = pe
    f.nvals = 1
    f.values = []
    f.blocked = False
    f.gotvalues = False
    f.error = None
    f.store = False
    f.store_id = 0
    f._requested = False
    f.num_borrowers = 0
    f.parent = None
    f.borrow_depth = 0
    return f


class CollectiveFuture(Future):

    def __init__(self, fid, gr, proxy, num_vals):
        super(CollectiveFuture, self).__init__(fid, gr, -1, num_vals)
        self.proxy = proxy

    def getTargetProxyEntryMethod(self):
        return self.proxy._coll_future_deposit_result

    def send(self, result=None):
        self.proxy._coll_future_deposit_result(self.fid, result)


# LocalFuture is a future meant to be used strictly locally. It should not be
# be sent to other PEs. It is more lightweight than a regular future: creation,
# sending to the future and resuming is faster.
class LocalFuture(object):

    def __init__(self):
        self.gr = getcurrent()  # greenlet that created the future

    def send(self, result=None):
        threadMgr.resumeThread(self.gr, result)

    def get(self):
        return threadMgr.pauseThread()


class LocalMultiFuture(LocalFuture):
    def __init__(self, num_vals):
        LocalFuture.__init__(self)
        self.num_vals = num_vals
        self.result = []

    def send(self, result=None):
        self.num_vals -= 1
        if result:
            self.result.append(result)
        if self.num_vals == 0:
            threadMgr.resumeThread(self.gr, self.result)


class EntryMethodThreadManager(object):

    def __init__(self, _charm):
        global charm, Charm4PyError, threadMgr
        from .charm import Charm4PyError
        charm = _charm
        threadMgr = self
        self.options = charm.options
        self.lastfid = 0  # future ID of the last future created on this PE
        self.futures = {}  # future ID -> Future object
        self.last_ref_fid = 0  # last object-store future (ObjectRef) ID
        self.borrowed_futures = {}  # (store_id, borrow key) -> Future sent to other PEs (Future.__getstate__)
        self.last_borrow_key = 0
        self.coll_futures = {}  # (future ID, obj) -> CollectiveFuture object

    def start(self):
        self.main_gr = getcurrent()  # main greenlet
        if not self.options.profiling:
            self.resumeThread = self._resumeThread
        else:
            self.resumeThread = self.resumeThread_prof
            self.main_gr.em_callstack = []

    def isMainThread(self):
        return getcurrent() == self.main_gr

    def objMigrating(self, obj):
        if obj._numthreads > 0:
            raise Charm4PyError('Migration of chares with active threads is not currently supported')

    def throwNotThreadedError(self):
        # the entry method running now is the one the C++ fast path ran last
        # (_ckdyn.last_ep()), unless the Python slow path ran one after it
        em = charm.last_em_exec
        ep = _ckdyn.last_ep()
        if em is None or ep != getattr(charm, '_last_ep_mark', None):
            em = charm.entryMethods.get(ep, em)
        if em is None:
            name = '<unknown>'
        else:
            name = em.C.__name__ + "." + em.name
        raise NotThreadedError("Method '" + name +
                               "' must be a couroutine to be able to suspend (decorate it with @coro)")

    def pauseThread(self):
        """ Called by an entry method thread to wait for something.
            Returns data that the thread was waiting for, or None if it was
            waiting for an event
        """
        gr = getcurrent()
        main_gr = self.main_gr
        if gr == main_gr:
            self.throwNotThreadedError()  # verify that not running on main thread
        if gr.notify:
            obj = gr.obj
            obj._thread_notify_target.threadPaused(obj._thread_notify_data)
        # while a coroutine of obj is suspended, load balancers must not move obj
        obj = gr.obj
        obj._nsuspended += 1
        if obj._nsuspended == 1 and getattr(obj, 'migratable', False):
            _ckdyn.set_migratable(obj, False)
        if gr.parent != main_gr:
            # this can happen with threaded chare constructors that are called
            # "inline" by Charm++ on the PE where the collection is created.
            # Initially it will switch back to the parent thread, but after that
            # we make the parent to be the main thread
            parent = gr.parent
            gr.parent = main_gr
            result = parent.switch()
        else:
            result = main_gr.switch()
        obj._nsuspended -= 1
        if obj._nsuspended == 0 and getattr(obj, 'migratable', False):
            _ckdyn.set_migratable(obj, True)
        return result

    def _resumeThread(self, gr, arg):
        """ Deposit a result or signal that a local entry method thread is waiting on,
            and resume it. This executes on the main thread.
        """
        #assert getcurrent() == self.main_gr
        if gr.notify:
            obj = gr.obj
            obj._thread_notify_target.threadResumed(obj._thread_notify_data)
        obj = gr.obj
        if _ckdyn.resume(gr, arg):
            obj._numthreads -= 1

    def resumeThread_prof(self, gr, arg):
        ems = getcurrent().em_callstack
        if len(ems) > 0:
            ems[-1].stopMeasuringTime()
        gr.em_callstack[-1].startMeasuringTime()
        self._resumeThread(gr, arg)
        gr.em_callstack[-1].stopMeasuringTime()
        if len(ems) > 0:
            ems[-1].startMeasuringTime()

    def createFuture(self, num_vals=1, store=False):
        """ Creates a new Future object by obtaining a unique (local) future ID. """
        gr = getcurrent()
        if store:
            return self._createObjectRef(num_vals)
        if gr == self.main_gr:
            self.throwNotThreadedError()
        # get a unique local Future ID
        global FIDMAXVAL
        futures = self.futures
        assert len(futures) < FIDMAXVAL, 'Too many pending futures, cannot create more'
        fid = (self.lastfid % FIDMAXVAL) + 1
        while fid in futures:
            fid = (fid % FIDMAXVAL) + 1
        self.lastfid = fid
        f = Future(fid, gr, charm._myPe, num_vals, store=store)
        futures[fid] = f
        return f

    def _createObjectRef(self, num_vals):
        """ An object-store future: an ObjectRef. Its id need only be unique
            among the objects this PE owns that are still referenced; it is not
            registered here, since no value is deposited into it (the value goes
            to the object store), and the object is freed when the last
            reference to it goes away (see charm4py/ray/_refs.py). """
        from .ray.object_ref import ObjectRef
        from .ray import _refs
        base = charm._myPe << 32
        fid = self.last_ref_fid
        while True:
            fid = (fid % FIDMAXVAL) + 1
            if not _refs.holds(base + fid):
                break
        self.last_ref_fid = fid
        return ObjectRef(fid, None, charm._myPe, num_vals, store=True)

    def createCollectiveFuture(self, fid, obj, proxy):
        """ fid is supplied in this case and has to be the same for all distributed chares """
        gr = getcurrent()
        if gr == self.main_gr:
            self.throwNotThreadedError()
        f = CollectiveFuture(fid, gr, proxy, 1)
        self.coll_futures[(fid, obj)] = f
        return f

    def depositFuture(self, fid, result):
        """ Set a value of a future that is being managed by this ThreadManager. """
        futures = self.futures
        try:
            f = futures[fid]
        except KeyError:
            raise Charm4PyError('No pending future with fid=' + str(fid) + '. A common reason is '
                                'sending to a future that already received its value(s)')
        if f.deposit(result):
            del futures[fid]
            # resume if a thread is blocked on the future
            # f.gr is a pooled worker greenlet: once the task that created f has
            # ended, it holds no obj (or another task's); only a blocked waiter's
            # obj is the one resumed
            obj = getattr(f.gr, 'obj', None) if f.blocked else None
            f.resume(self)
            # this is necessary because the result is being deposited from an
            # entry method of CharmRemote, not the object that we resumed
            if obj is not None and self.options.auto_flush_wait_queues and obj._cond_next is not None:
                obj.__flush_wait_queues__()

    def depositCollectiveFuture(self, fid, result, obj):
        f = self.coll_futures[(fid, obj)]
        if f.deposit(result):
            del self.coll_futures[(fid, obj)]
            del f.proxy
            f.resume(self)

    def cancelFuture(self, f):
        fid = f.fid
        del self.futures[fid]
        f.gotvalues = True
        f.values = [None] * f.nvals
        f.resume(self)

    # TODO: method to cancel collective future. the main issue with this is
    # that the future would need to be canceled on every chare waiting on it
